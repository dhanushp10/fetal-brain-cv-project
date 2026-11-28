"""
FetalBrainX-B3 — local classifier UI (Python only: Streamlit + PyTorch on the CPU).

    streamlit run app.py                                  # expects the Kaggle bundle in ./b3_final
    streamlit run app.py -- --bundle D:/models/b3_final   # or point to it

Loads b3_final/ (b3_seed*.pt + config.json + model_def.py saved by the Kaggle notebook) and shows, for every image:
prediction + confidence, top-5 / all 16 class probabilities, agreement of the 3 seed models, uncertainty flags, and
Grad-CAM heat-maps for the CNN branch (ConvNeXt-T), the transformer branch (Swin-T) and both combined.
"""
import argparse, hashlib, importlib.util, io, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--bundle", default=str(ROOT / "b3_final"))
BUNDLE = Path(ap.parse_known_args()[0].bundle)
LOW_CONF, CLOSE_MARGIN, MAX_SIDE = 0.60, 0.20, 900

NICE = {  # dataset folder names (spelling as in _classes.csv) -> readable names
    "anold-chiari-malformation": "Arnold–Chiari malformation", "arachnoid-cyst": "Arachnoid cyst", "cerebellah-hypoplasia": "Cerebellar hypoplasia",
    "colphocephaly": "Colpocephaly", "encephalocele": "Encephalocele", "holoprosencephaly": "Holoprosencephaly", "hydracenphaly": "Hydranencephaly",
    "intracranial-hemorrdge": "Intracranial haemorrhage", "intracranial-tumor": "Intracranial tumour", "m-magna": "Mega cisterna magna",
    "mild-ventriculomegaly": "Mild ventriculomegaly", "moderate-ventriculomegaly": "Moderate ventriculomegaly", "normal": "Normal",
    "polencephaly": "Porencephaly", "severe-ventriculomegaly": "Severe ventriculomegaly", "vein-of-galen": "Vein of Galen malformation"}
nice = lambda l: NICE.get(l, l)

st.set_page_config(page_title="FetalBrainX-B3", layout="wide")

# ------------------------------------------------------------------ model (loaded once per server start)
@st.cache_resource(show_spinner="Loading the B3 models…")
def load_bundle(bundle: str):
    spec = importlib.util.spec_from_file_location("model_def", Path(bundle) / "model_def.py")
    md = importlib.util.module_from_spec(spec); spec.loader.exec_module(md)    # same model / Grad-CAM code as on Kaggle
    models, cfg = md.load_models(bundle, device="cpu")
    return md, models, cfg

if not (BUNDLE / "config.json").exists() or not (BUNDLE / "model_def.py").exists():
    st.error(f"Model bundle not found in `{BUNDLE}`.\n\nUnzip **b3_final.zip** (downloaded from Kaggle) next to `app.py`, "
             "or run `streamlit run app.py -- --bundle <folder>`.")
    st.stop()
md, MODELS, CFG = load_bundle(str(BUNDLE))
CLASSES = CFG["class_names"]; SEEDS = [m["seed"] for m in CFG["members"]]

# ------------------------------------------------------------------ inference + Grad-CAM
def analyse(img: Image.Image, n_models: int):
    """Ensemble (or single-model) probabilities + Grad-CAM for the predicted class, both branches, averaged over the models."""
    x, gray = md.preprocess(img)
    models = MODELS[:n_models]
    t0 = time.perf_counter()
    with torch.enable_grad():
        outs = [(m(x), m.cnn_map, m.trans_map) for m in models]                    # one forward per model, graph kept for Grad-CAM
        per = [torch.softmax(o[0].detach(), 1)[0].numpy() for o in outs]
        probs = np.mean(per, 0); c = int(probs.argmax())
        cams = {"cnn": [], "trans": []}
        for logits, cmap, tmap in outs:
            g_c, g_t = torch.autograd.grad(logits[0, c], [cmap, tmap])
            cams["cnn"].append(md._cam(cmap, g_c, x.shape[-2:])); cams["trans"].append(md._cam(tmap, g_t, x.shape[-2:]))
    norm = lambda a: a / a.max() if a.max() > 0 else a
    cams = {k: norm(np.mean(v, 0)) for k, v in cams.items()}
    cams["combined"] = norm((cams["cnn"] + cams["trans"]) / 2)
    return dict(probs=probs, per=per, cams=cams, ms=(time.perf_counter() - t0) * 1000)

@st.cache_data(show_spinner=False, max_entries=64)
def analyse_cached(data: bytes, n_models: int):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))); img.load()
    return analyse(img, n_models)

def show_image(data: bytes, cam, alpha):
    """Original image (any size / aspect) with the 224x224 heat-map stretched over it — the same geometry the model saw."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("L")
    s = min(1.0, MAX_SIDE / max(img.size)); img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.BILINEAR)
    g = np.asarray(img, dtype=np.float32) / 255
    if cam is None: return np.repeat(g[..., None], 3, -1)
    m = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR), dtype=np.float32)[..., None] / 255
    a = alpha * m ** 0.8                                                            # weak regions stay see-through
    return ((1 - a) * g[..., None] + a * md._jet(m[..., 0])).clip(0, 1)

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Model", ["3-seed ensemble", "Single model (seed %d)" % SEEDS[0]] if len(MODELS) > 1 else [f"Single model (seed {SEEDS[0]})"],
                    help="The ensemble averages the 3 trained seeds: most accurate. One model is about 3x faster.")
    n_models = len(MODELS) if mode.startswith("3") else 1
    view = st.radio("Grad-CAM", ["Combined", "CNN branch (ConvNeXt-T)", "Transformer branch (Swin-T)", "Off"],
                    help="Regions that pushed the model towards the predicted class. CNN = local texture/edges, Swin = wider context.")
    alpha = st.slider("Heat-map strength", 0.0, 1.0, 0.6, 0.05)
    st.divider()
    m = CFG.get("ensemble_test_metrics") or {}
    st.caption(f"**Model:** {CFG['model']}  \n**Seeds:** {', '.join(map(str, SEEDS))}  \n"
               + (f"**Test (provided split, n={CFG.get('n_test')}):** accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}  \n" if m else "")
               + f"**Saved:** {CFG.get('saved', '?')}  \nRuns on CPU, nothing leaves this computer.")

# ------------------------------------------------------------------ input
st.title("FetalBrainX-B3")
st.caption("Fetal brain ultrasound · 16-class abnormality classifier with Grad-CAM · research prototype, not for clinical use")

if "history" not in st.session_state: st.session_state.history = {}   # key -> dict(name, data, result)
files = st.file_uploader("Ultrasound images (PNG / JPEG) — several at once is fine", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
samples = sorted((BUNDLE / "test_images").glob("*")) if (BUNDLE / "test_images").is_dir() else []
if samples:
    cols = st.columns(min(len(samples), 6))
    for col, p in zip(cols, samples):
        if col.button(nice(p.name.split("__")[0]), key=f"s_{p.name}", help=f"sample test image: {p.name}", width="stretch"):
            st.session_state.pending = (p.name, p.read_bytes())

inputs = [(f.name, f.getvalue()) for f in files or []]
if st.session_state.get("pending"): inputs.append(st.session_state.pending)

for name, data in inputs:
    key = f"{hashlib.md5(data).hexdigest()}_{n_models}"
    if key in st.session_state.history: continue
    try:
        with st.spinner(f"Analysing {name}…"):
            res = analyse_cached(data, n_models)
        st.session_state.history[key] = dict(name=name, data=data, res=res, n=n_models)
    except (UnidentifiedImageError, OSError):
        st.error(f"`{name}` could not be read as an image.")
    st.session_state.current = key
if not st.session_state.history:
    st.info("Upload an image, or click a sample above."); st.stop()

hist = st.session_state.history
keys = list(hist)[::-1]
cur = st.session_state.get("current", keys[0])
if len(keys) > 1:
    cur = st.selectbox("Showing", keys, index=keys.index(cur) if cur in keys else 0,
                       format_func=lambda k: f"{hist[k]['name']}  ·  {nice(CLASSES[int(hist[k]['res']['probs'].argmax())])}  ({'ensemble' if hist[k]['n'] > 1 else 'single'})")
    st.session_state.current = cur
e = hist[cur]; r = e["res"]; probs = r["probs"]; top = int(probs.argmax())
order = np.argsort(-probs)

# ------------------------------------------------------------------ result
left, right = st.columns([1, 1.15], gap="large")
with left:
    vkey = {"Combined": "combined", "CNN branch (ConvNeXt-T)": "cnn", "Transformer branch (Swin-T)": "trans"}.get(view)
    st.image(show_image(e["data"], r["cams"][vkey] if vkey else None, alpha), width="stretch",
             caption=f"{e['name']}" + (f" · Grad-CAM: {view}" if vkey else ""))
    if vkey:
        c1, c2, c3 = st.columns(3)
        for c, (lab, k) in zip((c1, c2, c3), [("CNN", "cnn"), ("Swin", "trans"), ("Combined", "combined")]):
            c.image(show_image(e["data"], r["cams"][k], 0.6), caption=lab, width="stretch")

with right:
    a, b = st.columns([2.2, 1])
    a.subheader(nice(CLASSES[top])); a.caption(f"dataset label: `{CLASSES[top]}`")
    b.metric("Confidence", f"{probs[top] * 100:.1f}%")
    votes = [CLASSES[int(p.argmax())] for p in r["per"]]
    agree = sum(v == CLASSES[top] for v in votes)
    if len(votes) > 1:
        (st.success if agree == len(votes) else st.warning)(f"{agree}/{len(votes)} seed models predict {nice(CLASSES[top])}"
            + ("" if agree == len(votes) else "  — others: " + ", ".join(f"seed {s} → {nice(v)}" for s, v in zip(SEEDS, votes) if v != CLASSES[top])))
    if probs[top] < LOW_CONF: st.warning(f"Low confidence (< {LOW_CONF:.0%}) — review this case.")
    if probs[order[0]] - probs[order[1]] < CLOSE_MARGIN:
        st.warning(f"Close second: {nice(CLASSES[order[1]])} ({probs[order[1]] * 100:.1f}%)")

    st.markdown("**Top 5**")
    top5 = pd.DataFrame({"Class": [nice(CLASSES[i]) for i in order[:5]], "Probability": probs[order[:5]]})
    st.dataframe(top5, hide_index=True, width="stretch",
                 column_config={"Probability": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0)})
    with st.expander("All 16 classes"):
        full = pd.DataFrame({"Class": [nice(CLASSES[i]) for i in order], "Dataset label": [CLASSES[i] for i in order], "Probability": probs[order]})
        if len(r["per"]) > 1:
            for s, p in zip(SEEDS, r["per"]): full[f"seed {s}"] = p[order]
        st.dataframe(full, hide_index=True, width="stretch",
                     column_config={"Probability": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0)})
    p = probs[probs > 0]; ent = float(-(p * np.log(p)).sum() / np.log(len(CLASSES)))
    st.caption(f"Mode: {'ensemble of %d' % e['n'] if e['n'] > 1 else 'single model'} · uncertainty (normalised entropy) {ent:.3f} · "
               f"model + Grad-CAM time {r['ms']:.0f} ms on CPU")

# ------------------------------------------------------------------ session table + CSV
st.divider()
rows = []
for k in keys:
    h = hist[k]; pr = h["res"]["probs"]; t = int(pr.argmax())
    rows.append({"file": h["name"], "prediction": nice(CLASSES[t]), "dataset_label": CLASSES[t], "confidence": round(float(pr[t]), 4),
                 "mode": "ensemble" if h["n"] > 1 else "single",
                 "seed_agreement": f"{sum(CLASSES[int(q.argmax())] == CLASSES[t] for q in h['res']['per'])}/{len(h['res']['per'])}",
                 **{f"p_{c}": round(float(pr[i]), 4) for i, c in enumerate(CLASSES)}})
df = pd.DataFrame(rows)
st.markdown(f"**This session** · {len(df)} image(s)")
st.dataframe(df[["file", "prediction", "confidence", "mode", "seed_agreement"]], hide_index=True, width="stretch")
c1, c2 = st.columns([1, 5])
c1.download_button("Download CSV", df.to_csv(index=False).encode(), "b3_predictions.csv", "text/csv")
if c2.button("Clear session"):
    st.session_state.history = {}; st.session_state.pop("pending", None); st.session_state.pop("current", None); st.rerun()
st.session_state.pop("pending", None)

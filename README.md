# FetalBrainX-B3: local app (Python only)

`app.py` is a Streamlit app. It loads the final **B3 model** (ConvNeXt-T + Swin-T + cross-attention, 3 seeds) that the Kaggle notebook saved, and shows the following for each image:

- **Prediction:** the predicted class, its confidence, the top 5 classes and all 16 classes.
- **Seed agreement:** whether the 3 seed models agree, with warnings for low confidence or a close second-best class.
- **Grad-CAM heatmaps:** for the **CNN branch**, the **Swin branch** and both **combined**, with a strength slider.
- **Session table:** every image you've checked, downloadable as a CSV.

Everything runs on the CPU and nothing leaves your computer.

## 1. Put the model next to the app

Unzip `b3_final.zip` (from Kaggle: *Output → B3_Final/b3_final.zip*) into this folder:

```
fetal-ui/
  app.py
  requirements.txt
  b3_final/
    b3_seed42.pt  b3_seed43.pt  b3_seed44.pt
    config.json   model_def.py  test_images/
```

## 2. Install (once)

Use Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows   (macOS/Linux: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 3. Run

```bash
streamlit run app.py
```

The browser opens at http://localhost:8501.

- **Images:** upload one or more, or click one of the sample test images.
- **Model and heatmap view:** switch these in the sidebar.

If the model is in a different folder, run `streamlit run app.py -- --bundle D:/path/to/b3_final`.

## Notes

- **What Grad-CAM uses:** the last 7×7 feature map of each branch, scaled up to the image size. The maps show roughly *where* the model looked, and are not exact lesion outlines.
- **Speed:** one image takes about 1–2 s for the ensemble, including Grad-CAM, and about 3 times faster with one model. A result is cached, so changing the view doesn't recompute it.
- **Not for clinical use:** this is a research prototype for a course project, not a medical device.
- **About the test scores:** they come from the provided test split, where 175 of the 176 images share a source scan with the training data.

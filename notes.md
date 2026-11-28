CNNs such as ResNet [18], DenseNet [19], EfficientNet [22] and ConvNeXt [20] build features from
local receptive fields. Vision transformers [25], [27] split the image into patch tokens and relate all tokens
through self-attention [24]; hierarchical variants such as Swin [26], PVTv2 [28] and MaxViT [29] restrict
or down-sample attention so that it scales to images. Cross-attention lets the tokens of one representation
query another [30]; in a CNN–transformer hybrid it allows every location of one branch to retrieve the
information it needs from the other.


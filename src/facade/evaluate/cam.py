"""Class activation maps for a linear classifier on globally average pooled CNN features.

With global average pooling followed by a linear model, Grad-CAM reduces to the class
activation map of Zhou et al. (2016), so no gradients are needed.
"""

from __future__ import annotations

import numpy as np


def linear_weights(pipeline) -> tuple[np.ndarray, float]:
    """Weights and bias of the decision function on raw (unstandardised) features, for a
    binary pipeline of StandardScaler and LogisticRegression. Positive means classes_[1]."""
    scaler = pipeline.named_steps["standardscaler"]
    model = pipeline.named_steps["logisticregression"]
    if model.coef_.shape[0] != 1:
        raise ValueError("a binary classifier is expected")
    w = model.coef_[0] / scaler.scale_
    return w, float(model.intercept_[0] - w @ scaler.mean_)

def class_activation_map(activations: np.ndarray, w: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Evidence map (h, w) from feature maps (k, h, w). With sign +1 it shows evidence for
    classes_[1], with -1 for classes_[0]. Its mean plus the bias is the decision function."""
    return sign * np.tensordot(w, activations, axes=(0, 0))

def normalise(cam: np.ndarray) -> np.ndarray:
    """Positive evidence scaled to 0-1, as in Grad-CAM."""
    cam = np.maximum(cam, 0)
    top = cam.max()
    return cam / top if top > 0 else cam

def feature_maps(backbone, batch) -> np.ndarray:
    """Last convolutional feature maps (n, k, h, w) of a torchvision model with `features`."""
    import torch

    with torch.inference_mode():
        return backbone.features(batch).numpy()


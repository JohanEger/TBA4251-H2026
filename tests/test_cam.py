import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from facade.evaluate.cam import class_activation_map, linear_weights, normalise


def fitted(seed=0, k=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(3, 2, (80, k))
    y = np.where(X[:, 0] + rng.normal(0, 1, 80) > 3, "timber", "non-timber")
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y), rng

def test_linear_weights_reproduce_decision_function():
    model, rng = fitted()
    w, b = linear_weights(model)
    X = rng.normal(3, 2, (5, 6))
    assert X @ w + b == pytest.approx(model.decision_function(X))

def test_map_mean_plus_bias_is_decision_function():
    model, rng = fitted()
    w, b = linear_weights(model)
    fmaps = rng.random((6, 7, 7))                                 # feature maps (k, h, w)
    pooled = fmaps.mean(axis=(1, 2))
    cam = class_activation_map(fmaps, w)
    assert cam.shape == (7, 7)
    assert cam.mean() + b == pytest.approx(model.decision_function(pooled[None])[0])
    assert class_activation_map(fmaps, w, sign=-1) == pytest.approx(-cam)

def test_normalise():
    out = normalise(np.array([[-1.0, 0.5], [2.0, 0.0]]))
    assert out.tolist() == [[0.0, 0.25], [1.0, 0.0]]
    assert normalise(-np.ones((2, 2))).tolist() == [[0.0, 0.0], [0.0, 0.0]]

def test_three_classes_rejected():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 3)), np.array(["a", "b", "c"] * 10)
    with pytest.raises(ValueError, match="binary"):
        linear_weights(make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y))

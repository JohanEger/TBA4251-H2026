import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from facade.config import load_config
from facade.evaluate.metrics import (
    bootstrap_weights,
    confusion,
    encode,
    evaluate,
    majority_predictions,
    paired_difference,
    scores,
    wilson,
)

CLASSES = ["masonry", "render", "timber"]


def labels(n=200, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.choice(CLASSES, n, p=[0.15, 0.25, 0.6])
    pred = np.where(rng.random(n) < 0.7, true, rng.choice(CLASSES, n))
    return true, pred


def test_point_metrics_match_sklearn():
    true, pred = labels()
    s = scores(confusion(*encode(true, pred, CLASSES), 3))
    assert s["macro_f1"] == pytest.approx(f1_score(true, pred, labels=CLASSES, average="macro"))
    assert s["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(true, pred))
    assert s["accuracy"] == pytest.approx(accuracy_score(true, pred))
    assert s["f1"].tolist() == pytest.approx(f1_score(true, pred, labels=CLASSES, average=None).tolist())


def test_weighted_confusion_equals_repeated_rows():
    t, p = encode(["a", "b", "b"], ["a", "a", "b"], ["a", "b"])
    C = confusion(t, p, 2, np.array([[2.0, 0.0, 1.0]]))
    assert C[0].tolist() == [[2, 0], [0, 1]]


def test_missing_class_counts_as_zero():
    s = scores(confusion(*encode(["a", "a"], ["a", "a"], ["a", "b"]), 2))
    assert s["f1"].tolist() == [1.0, 0.0]
    assert s["balanced_accuracy"] == 1.0


def test_bootstrap_weights_resample_whole_units():
    units = ["c1", "c1", "c2", "c3", "c3", "c3"]
    w = bootstrap_weights(units, 500, seed=1)
    assert w.shape == (500, 6)
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 5]).all()
    assert (w[:, [0, 2, 3]].sum(axis=1) == 3).all()              # three units drawn per sample
    np.testing.assert_array_equal(w, bootstrap_weights(units, 500, seed=1))


def test_evaluate_interval_and_per_class():
    true, pred = labels()
    row = evaluate(true, pred, CLASSES, np.arange(len(true)), n_boot=500, seed=0)
    assert row["macro_f1_low"] <= row["macro_f1"] <= row["macro_f1_high"]
    assert row["macro_f1_high"] - row["macro_f1_low"] > 0.02
    assert row["support_timber"] == (true == "timber").sum()
    assert {"precision_render", "recall_render", "f1_render"} <= set(row)


def frame(true, pred):
    return pd.DataFrame({"b": [str(k) for k in range(len(true))], "true": true, "pred": pred,
                         "cell": [f"c{k // 10}" for k in range(len(true))]})


def test_paired_difference():
    true, pred = labels()
    perfect, model = frame(true, true), frame(true, pred)
    same = paired_difference(model, model, "b", CLASSES, "b", n_boot=200)
    assert same["difference"] == same["low"] == same["high"] == 0
    d = paired_difference(perfect, model.sample(frac=1, random_state=0), "b", CLASSES, "cell", n_boot=200)
    assert d["difference"] == pytest.approx(1 - f1_score(true, pred, labels=CLASSES, average="macro"))
    assert d["low"] > 0 and d["share_above_zero"] == 1.0
    with pytest.raises(ValueError, match="same rows"):
        paired_difference(perfect, model.iloc[:-1], "b", CLASSES, "b", n_boot=10)


def test_majority_predictions():
    assert majority_predictions(np.array(["t", "t", "r"])).tolist() == ["t", "t", "t"]


def test_project_config_has_evaluate_settings():
    ev = load_config()["evaluate"]
    assert ev["n_boot"] >= 1000 and 0 < ev["ci"] < 1
    assert all(len(pair) == 2 for pair in ev["comparisons"])


def test_wilson():
    lo, hi = wilson([0, 5], [10, 10])
    assert lo[0] == pytest.approx(0) and 0 < hi[0] < 0.35
    assert lo[1] < 0.5 < hi[1] and lo[1] == pytest.approx(1 - hi[1])


def test_wilson_known_values():
    lo, hi = wilson(5, 50)
    assert lo == pytest.approx(0.0435, abs=1e-3) and hi == pytest.approx(0.2136, abs=1e-3)
    assert all(np.isnan(wilson(0, 0)))

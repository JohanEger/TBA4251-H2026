"""Classification metrics with bootstrap intervals over buildings or grid cells."""

from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["macro_f1", "balanced_accuracy", "accuracy"]

def encode(true, pred, classes) -> tuple[np.ndarray, np.ndarray]:
    """Labels as integer codes in the order of `classes`."""
    index = {c: k for k, c in enumerate(classes)}
    return np.array([index[c] for c in true]), np.array([index[c] for c in pred])

def confusion(true_idx, pred_idx, k: int, weights=None) -> np.ndarray:
    """Confusion matrix with rows true and columns predicted.

    `weights` of shape (n,) weights the rows, and (b, n) gives one matrix per row of weights.
    """
    cell = np.asarray(true_idx) * k + np.asarray(pred_idx)
    onehot = np.zeros((len(cell), k * k))
    onehot[np.arange(len(cell)), cell] = 1
    w = np.ones(len(cell)) if weights is None else np.asarray(weights, dtype=float)
    return (w @ onehot).reshape(w.shape[:-1] + (k, k))

def scores(C: np.ndarray) -> dict:
    """Metrics from confusion matrices of shape (..., k, k). Undefined ratios count as 0.

    Macro F1 averages over all classes, balanced accuracy over the classes present.
    """
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    true_n, pred_n = C.sum(axis=-1), C.sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(pred_n > 0, tp / pred_n, 0.0)
        recall = np.where(true_n > 0, tp / true_n, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
        accuracy = tp.sum(axis=-1) / C.sum(axis=(-2, -1))
    present = true_n > 0
    return {"macro_f1": f1.mean(axis=-1),
            "balanced_accuracy": (recall * present).sum(axis=-1) / present.sum(axis=-1),
            "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}

def bootstrap_weights(units, n_boot: int, seed: int) -> np.ndarray:
    """Weights (n_boot, n) from resampling whole units (buildings or cells) with replacement."""
    codes, uniques = pd.factorize(pd.Series(np.asarray(units)))
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(uniques), np.full(len(uniques), 1 / len(uniques)), size=n_boot)
    return counts[:, codes].astype(float)

def percentiles(samples, ci: float) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)

def evaluate(true, pred, classes, units, n_boot: int = 2000, seed: int = 0,
             ci: float = 0.95) -> dict:
    """Point metrics with bootstrap intervals, and precision, recall and F1 per class."""
    t, p = encode(true, pred, classes)
    k = len(classes)
    point = scores(confusion(t, p, k))
    boot = scores(confusion(t, p, k, bootstrap_weights(units, n_boot, seed)))
    row = {"n": len(t)}
    for m in METRICS:
        row[m] = float(point[m])
        row[f"{m}_low"], row[f"{m}_high"] = percentiles(boot[m], ci)
    for j, c in enumerate(classes):
        for m in ("precision", "recall", "f1"):
            row[f"{m}_{c}"] = float(point[m][j])
        row[f"support_{c}"] = int((t == j).sum())
    return row

def paired_difference(a: pd.DataFrame, b: pd.DataFrame, key: str, classes, units_col: str,
                      metric: str = "macro_f1", n_boot: int = 2000, seed: int = 0,
                      ci: float = 0.95) -> dict:
    """Difference a minus b in `metric` for the same rows (matched on `key`), with a paired
    bootstrap that resamples whole units in `units_col` of `a`."""
    cols = list(dict.fromkeys([key, "true", "pred", units_col]))
    m = a[cols].merge(b[[key, "true", "pred"]], on=key, suffixes=("_a", "_b"), validate="one_to_one")
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError("a and b do not cover the same rows")
    if (m["true_a"] != m["true_b"]).any():
        raise ValueError("a and b have different labels for the same rows")
    k = len(classes)
    t, pa = encode(m["true_a"], m["pred_a"], classes)
    _, pb = encode(m["true_b"], m["pred_b"], classes)
    w = bootstrap_weights(m[units_col], n_boot, seed)
    point = scores(confusion(t, pa, k))[metric] - scores(confusion(t, pb, k))[metric]
    diff = scores(confusion(t, pa, k, w))[metric] - scores(confusion(t, pb, k, w))[metric]
    low, high = percentiles(diff, ci)
    return {"difference": float(point), "low": low, "high": high,
            "share_above_zero": float((diff > 0).mean()), "n": len(m)}

def wilson(k, n, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a proportion k / n. Missing (NaN) where n is 0."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

def majority_predictions(true) -> np.ndarray:
    """The most common label for every row."""
    values, counts = np.unique(np.asarray(true), return_counts=True)
    return np.full(len(true), values[counts.argmax()], dtype=object)

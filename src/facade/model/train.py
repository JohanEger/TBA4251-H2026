"""Logistic regression on image embeddings with cross-validation grouped by building."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def image_features(emb: dict, flip_mean: bool = True) -> np.ndarray:
    """Feature matrix, the mean of the image and its mirror if both are available."""
    if flip_mean and emb.get("features_flip") is not None:
        return (emb["features"] + emb["features_flip"]) / 2
    return emb["features"]

def building_weights(y, groups) -> np.ndarray:
    """Per-image weights that give every class the same total weight, counted in buildings.

    The images of a building share its weight, so a building with many images does not
    count more than a building with one.
    """
    df = pd.DataFrame({"y": np.asarray(y), "g": np.asarray(groups)})
    n_images = df.groupby("g")["g"].transform("size")
    b = df.drop_duplicates("g")
    per_class = b["y"].value_counts()
    class_weight = len(b) / (len(per_class) * per_class)
    return (df["y"].map(class_weight) / n_images).to_numpy()

def fit(X, y, groups, C: float, max_iter: int = 5000):
    """Standardisation and logistic regression, fitted with building weights."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=max_iter))
    model.fit(X, y, logisticregression__sample_weight=building_weights(y, groups))
    return model

def predict(model, X, classes) -> np.ndarray:
    """Class probabilities with columns in the order of `classes`."""
    fitted = list(model.classes_)
    missing = [c for c in classes if c not in fitted]
    if missing:
        raise ValueError(f"classes {missing} were not in the training data")
    return model.predict_proba(X)[:, [fitted.index(c) for c in classes]]

def to_buildings(proba, classes, groups) -> pd.DataFrame:
    """Mean probability per building and the class with the highest mean."""
    b = pd.DataFrame(proba, columns=list(classes)).groupby(np.asarray(groups), sort=False).mean()
    b["pred"] = np.asarray(classes)[b[list(classes)].to_numpy().argmax(axis=1)]
    return b

def building_macro_f1(y, proba, classes, groups) -> float:
    """Macro F1 over buildings, with probabilities averaged per building."""
    b = to_buildings(proba, classes, groups)
    truth = pd.Series(np.asarray(y), index=np.asarray(groups)).groupby(level=0).first()
    return f1_score(truth.reindex(b.index), b["pred"], labels=list(classes),
                    average="macro", zero_division=0)

def choose_C(X, y, groups, folds, Cs, max_iter: int = 5000) -> tuple[float, dict]:
    """C with the best building macro F1 when each fold in `folds` is left out in turn.

    Predictions are pooled over the left-out folds before scoring. Ties go to the
    smaller C (stronger regularisation).
    """
    classes = np.unique(y)
    scores = {}
    for C in sorted(Cs):
        proba = np.zeros((len(y), len(classes)))
        for f in np.unique(folds):
            train, test = folds != f, folds == f
            model = fit(X[train], y[train], groups[train], C, max_iter)
            proba[test] = predict(model, X[test], classes)
        scores[C] = building_macro_f1(y, proba, classes, groups)
    best = max(scores, key=lambda c: (scores[c], -c))
    return best, scores

def cross_validate(X, y, groups, folds, Cs, max_iter: int = 5000,
                   log: Callable | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Out-of-fold probabilities for every image.

    For each test fold, C is chosen on the other folds only, then the model is refitted
    on all of them. Returns probabilities, class order and the chosen C per fold.
    """
    X, y, groups, folds = map(np.asarray, (X, y, groups, folds))
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)))
    chosen = {}
    for f in np.unique(folds):
        train, test = folds != f, folds == f
        C, _ = choose_C(X[train], y[train], groups[train], folds[train], Cs, max_iter)
        model = fit(X[train], y[train], groups[train], C, max_iter)
        proba[test] = predict(model, X[test], classes)
        chosen[f.item() if hasattr(f, "item") else f] = C
        if log:
            log(f"fold {f}: C = {C}")
    return proba, classes, chosen

def prediction_path(processed: Path | str, run: str, task: str, split: str, level: str) -> Path:
    """File with the out-of-fold predictions of a run, e.g. level "images" or "buildings"."""
    return Path(processed) / f"predictions_{run}_{task}_{split}_{level}.csv"

def prediction_tables(ds: pd.DataFrame, building: str, target: str, fold_col: str,
                      proba, classes, chosen: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-fold predictions per image and per building (mean probability)."""
    p_cols = [f"p_{c}" for c in classes]
    images = ds[["image_id", building]].copy()
    images["fold"] = ds[fold_col].to_numpy()
    images["C"] = images["fold"].map(chosen)
    images["true"] = ds[target].to_numpy()
    images = images.join(pd.DataFrame(proba, columns=p_cols, index=images.index))
    images["pred"] = np.asarray(classes)[np.asarray(proba).argmax(axis=1)]

    agg = images.groupby(building, sort=False).agg(
        true=("true", "first"), fold=("fold", "first"), n_images=("image_id", "size"),
        **{c: (c, "mean") for c in p_cols})
    agg["pred"] = np.asarray(classes)[agg[p_cols].to_numpy().argmax(axis=1)]
    coords = ds.drop_duplicates(building).set_index(building)[["x", "y", "cell"]]
    return images, agg.join(coords).reset_index()

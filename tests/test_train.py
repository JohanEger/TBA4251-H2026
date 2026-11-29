import numpy as np
import pandas as pd
import pytest

from facade.config import load_config
from facade.model import train

CLASSES3 = ("timber", "render", "masonry")

def synthetic(n_buildings=60, n_folds=5, seed=0, classes=CLASSES3):
    """Separable embeddings, 1-3 images per building, folds by building."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(classes, n_buildings)
    centres = {c: rng.normal(0, 3, 8) for c in classes}
    rows = [(str(b), labels[b], centres[labels[b]] + rng.normal(0, 1, 8))
            for b in range(n_buildings) for _ in range(rng.integers(1, 4))]
    groups = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    X = np.stack([r[2] for r in rows])
    folds = np.array([int(g) % n_folds for g in groups])
    return X, y, groups, folds

def test_building_weights_balance_classes_and_share_within_building():
    w = train.building_weights(["a", "a", "a", "b"], ["1", "1", "2", "3"])
    assert w.tolist() == pytest.approx([0.375, 0.375, 0.75, 1.5])
    assert w[:3].sum() == pytest.approx(w[3])                 # equal total per class

def test_image_features_mean_of_flip():
    emb = {"features": np.array([[0.0, 2.0]]), "features_flip": np.array([[2.0, 0.0]])}
    assert train.image_features(emb).tolist() == [[1.0, 1.0]]
    assert train.image_features(emb, flip_mean=False).tolist() == [[0.0, 2.0]]

def test_to_buildings_averages_probabilities():
    b = train.to_buildings(np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]]), ["a", "b"], ["1", "1", "2"])
    assert b.loc["1", "a"] == pytest.approx(0.55)
    assert b["pred"].tolist() == ["a", "b"]

def test_cross_validate_separable_three_classes():
    X, y, groups, folds = synthetic()
    Cs = [0.01, 1]
    proba, classes, chosen = train.cross_validate(X, y, groups, folds, Cs, max_iter=2000)
    assert classes.tolist() == ["masonry", "render", "timber"]
    assert proba.sum(axis=1) == pytest.approx(np.ones(len(y)))
    assert set(chosen) == set(range(5)) and set(chosen.values()) <= set(Cs)
    assert train.building_macro_f1(y, proba, classes, groups) > 0.9

def test_cross_validate_binary():
    X, y, groups, folds = synthetic(classes=("timber", "non-timber"))
    proba, classes, _ = train.cross_validate(X, y, groups, folds, [0.1], max_iter=2000)
    assert classes.tolist() == ["non-timber", "timber"] and proba.shape == (len(y), 2)

def test_test_fold_never_used_in_training(monkeypatch):
    X, y, groups, folds = synthetic()
    X = np.column_stack([folds.astype(float), X])           # fold id shows which rows a fit gets
    seen, real_fit = [], train.fit

    def spy(X_, y_, g_, C, max_iter):
        seen.append(set(X_[:, 0].astype(int)))
        return real_fit(X_, y_, g_, C, max_iter)

    monkeypatch.setattr(train, "fit", spy)
    Cs = [0.01, 1]
    train.cross_validate(X, y, groups, folds, Cs, max_iter=2000)
    per_test_fold = len(Cs) * 4 + 1                         # inner fits, then the refit
    assert len(seen) == 5 * per_test_fold
    for k, f in enumerate(range(5)):
        chunk = seen[k * per_test_fold:(k + 1) * per_test_fold]
        assert all(f not in s for s in chunk)
        assert chunk[-1] == set(range(5)) - {f}

def test_predict_raises_for_class_missing_in_training():
    X, y, groups, _ = synthetic()
    keep = y != "masonry"
    model = train.fit(X[keep], y[keep], groups[keep], 1.0)
    with pytest.raises(ValueError, match="not in the training data"):
        train.predict(model, X, ["masonry", "render", "timber"])

def test_prediction_tables():
    ds = pd.DataFrame({"image_id": list("abc"), "bygningsnummer": ["1", "1", "2"],
                       "binary": ["timber", "timber", "non-timber"], "fold_spatial": [0, 0, 1],
                       "x": [1.0, 1.0, 2.0], "y": [5.0, 5.0, 6.0], "cell": ["c", "c", "d"]})
    proba = np.array([[0.2, 0.8], [0.6, 0.4], [0.7, 0.3]])
    images, buildings = train.prediction_tables(ds, "bygningsnummer", "binary", "fold_spatial",
                                                proba, np.array(["non-timber", "timber"]), {0: 0.1, 1: 1.0})
    assert images["pred"].tolist() == ["timber", "non-timber", "non-timber"]
    assert images["C"].tolist() == [0.1, 0.1, 1.0]
    b = buildings.set_index("bygningsnummer")
    assert b.loc["1", "n_images"] == 2 and b.loc["1", "p_timber"] == pytest.approx(0.6)
    assert b["pred"].tolist() == ["timber", "non-timber"]
    assert b.loc["2", "cell"] == "d"

def test_project_config_has_train_settings():
    t = load_config()["train"]
    assert set(t["tasks"].values()) <= {"binary", "label"}
    assert set(t["splits"].values()) <= {"fold_spatial", "fold_random"}
    assert t["C"] and all(c > 0 for c in t["C"])

def test_project_config_has_finetune_settings():
    cfg = load_config()
    ft = cfg["finetune"]
    assert ft["task"] in cfg["train"]["tasks"]
    assert set(ft["splits"]) <= set(cfg["train"]["splits"])
    assert ft["epochs"] >= 1 and ft["trainable_blocks"] >= 1
    assert 0 < ft["scale"][0] <= ft["scale"][1] <= 1


def test_prediction_path(tmp_path):
    path = train.prediction_path(tmp_path, "efficientnet_b0_224", "binary", "spatial", "buildings")
    assert path == tmp_path / "predictions_efficientnet_b0_224_binary_spatial_buildings.csv"

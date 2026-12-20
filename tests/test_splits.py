import numpy as np
import pandas as pd
import pytest

from facade.config import load_config
from facade.evaluate.splits import add_folds, assign_to_folds, check_folds, fold_summary, grid_cells, nearest_training

B = "bygningsnummer"


def test_grid_cells():
    cells = grid_cells(pd.Series([0.0, 499.9, 500.0, -0.1]), pd.Series([0.0, 0.0, 1000.0, 0.0]), 500)
    assert cells.tolist() == ["0_0", "0_0", "1_2", "-1_0"]


def test_assign_to_folds_balances_both_counts():
    counts = pd.DataFrame({"non_timber": [3, 3, 2, 2, 1, 1, 0, 0, 0, 0], "buildings": [10] * 10},
                          index=list("abcdefghij"))
    folds = assign_to_folds(counts, n_folds=2, seed=0)
    load = counts.groupby(folds).sum()
    assert load["non_timber"].tolist() == [6, 6]
    assert load["buildings"].tolist() == [50, 50]


def test_assign_to_folds_reproducible_and_needs_enough_groups():
    counts = pd.DataFrame({"non_timber": [1, 0, 2, 0, 1, 0], "buildings": [3, 1, 4, 1, 5, 9]},
                          index=list("abcdef"))
    pd.testing.assert_series_equal(assign_to_folds(counts, 3, 7), assign_to_folds(counts, 3, 7))
    with pytest.raises(ValueError, match="cannot fill"):
        assign_to_folds(counts.head(2), 3, 7)


def synthetic(n=60, seed=1):
    rng = np.random.default_rng(seed)
    b = pd.DataFrame({B: [str(i) for i in range(n)],
                      "x": rng.uniform(0, 3000, n), "y": rng.uniform(0, 3000, n),
                      "label": rng.choice(["timber", "render", "masonry"], n, p=[0.6, 0.25, 0.15])})
    ds = b.loc[b.index.repeat(2)].reset_index(drop=True)   # two images per building
    ds["image_id"] = [f"im{k}" for k in range(len(ds))]
    ds["binary"] = np.where(ds["label"] == "timber", "timber", "non-timber")
    return ds


def test_add_folds_keeps_cells_and_buildings_together():
    ds = synthetic()
    out = add_folds(ds, B, n_folds=5, cell_size=500, seed=42)
    assert len(out) == len(ds)
    assert out[["fold_spatial", "fold_random"]].notna().all().all()
    assert set(out["fold_spatial"]) == set(range(5)) == set(out["fold_random"])
    assert out.groupby("cell")["fold_spatial"].nunique().max() == 1
    assert out.groupby(B)["fold_random"].nunique().max() == 1
    assert isinstance(check_folds(out, B), list)            # does not raise


def test_check_folds_detects_split_building():
    out = add_folds(synthetic(), B, n_folds=5, cell_size=500, seed=42)
    first = out.index[out[B] == "0"][0]
    out.loc[first, "fold_random"] = (out.loc[first, "fold_random"] + 1) % 5
    with pytest.raises(ValueError, match="building is split"):
        check_folds(out, B)


def test_check_folds_warns_on_thin_folds():
    out = add_folds(synthetic(), B, n_folds=5, cell_size=500, seed=42)
    assert check_folds(out, B, min_non_timber=1000)          # every fold is too thin


def test_fold_summary_counts():
    ds = pd.DataFrame({B: ["1", "1", "2", "3"], "image_id": list("abcd"),
                       "label": ["timber", "timber", "render", "masonry"],
                       "binary": ["timber", "timber", "non-timber", "non-timber"],
                       "cell": ["c1", "c1", "c1", "c2"], "fold_spatial": [0, 0, 0, 1]})
    s = fold_summary(ds, B, "fold_spatial")
    assert s.loc[0, "timber images"] == 2
    assert s.loc[0, "buildings"] == 2
    assert s.loc[1, "non-timber buildings"] == 1
    assert s["cells"].tolist() == [1, 1]


def test_project_config_has_split_settings():
    s = load_config()["split"]
    assert s["method"] in ("spatial", "random")
    assert s["n_folds"] >= 2 and s["cell_size"] > 0 and s["min_non_timber"] >= 0


def test_nearest_training_skips_own_fold():
    b = pd.DataFrame({"x": [0, 1, 10, 13], "y": [0, 0, 0, 4], "fold": [0, 0, 1, 1]}, index=[7, 8, 9, 10])
    nearest, distance = nearest_training(b, "fold")
    assert nearest.tolist() == [2, 2, 1, 1]
    assert distance == pytest.approx([10, 9, 9, np.hypot(12, 4)])

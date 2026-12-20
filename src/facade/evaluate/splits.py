"""Cross-validation folds grouped by building, blocked in space or random (D19) """

from __future__ import annotations

import numpy as np
import pandas as pd

FOLD_COLUMNS = ["fold_spatial", "fold_random"]

def grid_cells(x: pd.Series, y: pd.Series, cell_size: float) -> pd.Series:
    """Grid cell ID "col_row" for coordinates in a metric CRS."""
    col = np.floor(np.asarray(x, dtype=float) / cell_size).astype(int)
    row = np.floor(np.asarray(y, dtype=float) / cell_size).astype(int)
    return pd.Series([f"{c}_{r}" for c, r in zip(col, row)], index=getattr(x, "index", None))

def assign_to_folds(counts: pd.DataFrame, n_folds: int, seed: int) -> pd.Series:
    """Assign groups (rows of `counts`) to folds so the counts in each column are balanced.

    Groups are shuffled with `seed`, sorted by the counts (first column first, largest
    first), and each is given to the fold with the smallest summed share of the totals.
    """
    if len(counts) < n_folds:
        raise ValueError(f"{len(counts)} groups cannot fill {n_folds} folds")
    order = counts.sample(frac=1, random_state=np.random.default_rng(seed))
    keys = [-order[c].to_numpy() for c in reversed(counts.columns)]
    order = order.iloc[np.lexsort(keys)]                  # stable, so ties keep the shuffle
    totals = counts.sum().clip(lower=1).to_numpy(dtype=float)
    load = np.zeros((n_folds, counts.shape[1]))
    folds = {}
    for group, row in zip(order.index, order.to_numpy(dtype=float)):
        f = int(np.argmin((load / totals).sum(axis=1)))
        folds[group] = f
        load[f] += row
    return pd.Series(folds).reindex(counts.index)


def group_counts(b: pd.DataFrame, group: str) -> pd.DataFrame:
    """Non-timber buildings and all buildings per group, from one row per building."""
    return pd.DataFrame({"non_timber": b["binary"].ne("timber").groupby(b[group]).sum(),
                         "buildings": b.groupby(group).size()})


def add_folds(ds: pd.DataFrame, building: str, n_folds: int, cell_size: float,
              seed: int) -> pd.DataFrame:
    """Add `cell`, `fold_spatial` (whole grid cells) and `fold_random` (whole buildings).

    Both use the same balanced assignment, so the splits differ only in the grouping unit.
    """
    b = ds.drop_duplicates(building)[[building, "binary", "x", "y"]].copy()
    b["cell"] = grid_cells(b["x"], b["y"], cell_size)
    b["fold_spatial"] = b["cell"].map(assign_to_folds(group_counts(b, "cell"), n_folds, seed))
    b["fold_random"] = b[building].map(assign_to_folds(group_counts(b, building), n_folds, seed))
    return ds.merge(b[[building, "cell"] + FOLD_COLUMNS], on=building, how="left",
                    validate="many_to_one")


def check_folds(ds: pd.DataFrame, building: str, min_non_timber: int = 5) -> list[str]:
    """Raise if a building or cell is split across folds. Return warnings for thin folds."""
    for col in FOLD_COLUMNS:
        if ds[col].isna().any():
            raise ValueError(f"{col} has missing folds")
        if ds.groupby(building)[col].nunique().max() > 1:
            raise ValueError(f"a building is split across {col}")
    if ds.groupby("cell")["fold_spatial"].nunique().max() > 1:
        raise ValueError("a grid cell is split across spatial folds")
    warnings = []
    b = ds.drop_duplicates(building)
    for col in FOLD_COLUMNS:
        nt = b["binary"].ne("timber").groupby(b[col]).sum()
        for fold, n in nt[nt < min_non_timber].items():
            warnings.append(f"{col} {fold} has only {n} non-timber buildings")
    return warnings


def fold_summary(ds: pd.DataFrame, building: str, fold_col: str) -> pd.DataFrame:
    """Buildings and images per class in each fold."""
    b = ds.drop_duplicates(building)
    out = (pd.crosstab(b[fold_col], b["label"]).add_suffix(" buildings")
           .join(pd.crosstab(ds[fold_col], ds["label"]).add_suffix(" images")))
    out["non-timber buildings"] = b["binary"].ne("timber").groupby(b[fold_col]).sum()
    out["buildings"] = b.groupby(fold_col).size()
    out["images"] = ds.groupby(fold_col).size()
    if fold_col == "fold_spatial" and "cell" in ds:
        out["cells"] = b.groupby(fold_col)["cell"].nunique()
    return out


def nearest_training(b: pd.DataFrame, fold_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Row position of, and distance (m) to, the nearest building in another fold.

    `b` has one row per building with metric `x`, `y`. Copying the label of that building
    is a baseline that uses location only, since the other folds are the training data.
    """
    xy, fold = b[["x", "y"]].to_numpy(dtype=float), b[fold_col].to_numpy()
    dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    dist[fold[:, None] == fold[None]] = np.inf
    nearest = dist.argmin(axis=1)
    return nearest, dist[np.arange(len(b)), nearest]

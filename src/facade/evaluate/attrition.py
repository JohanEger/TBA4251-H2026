"""Attrition through M2: buildings and images left after each step, per class."""

from __future__ import annotations

import pandas as pd

from facade.config import building_id_field
from facade.data.labels import CLASSES


def step_counts(df: pd.DataFrame, building: str, has_images: bool) -> dict:
    """Buildings (and images) per class in one step."""
    b = df.drop_duplicates(building)["label"].value_counts()
    row = {f"{c} buildings": int(b.get(c, 0)) for c in CLASSES}
    row["buildings"] = int(sum(row.values()))
    if has_images:
        i = df.drop_duplicates("image_id")["label"].value_counts() if "image_id" in df else pd.Series(dtype=int)
        for c in CLASSES:
            row[f"{c} images"] = int(i.get(c, 0))
        row["images"] = int(sum(row[f"{c} images"] for c in CLASSES))
    return row


def attrition_table(steps: dict[str, pd.DataFrame], building: str | None = None) -> pd.DataFrame:
    """One row per step, in the given order, with buildings and images per class.

    Each frame needs `building` and `label`, and `image_id` if images are counted.
    The share of the first step's buildings left is added per class. `building` defaults
    to the building ID column in config.yaml.
    """
    building = building or building_id_field()
    rows = {name: step_counts(df, building, "image_id" in df.columns) for name, df in steps.items()}
    out = pd.DataFrame(rows).T
    first = out.iloc[0]
    for c in CLASSES + [""]:
        col = f"{c} buildings".strip()
        out[f"{c} kept".strip()] = out[col] / first[col] if first[col] else float("nan")
    order = ([f"{c} buildings" for c in CLASSES] + ["buildings"]
             + [f"{c} images" for c in CLASSES if f"{c} images" in out] + (["images"] if "images" in out else [])
             + [f"{c} kept" for c in CLASSES] + ["kept"])
    return out[order]


def last_step(steps: dict[str, pd.DataFrame], building: str | None = None) -> pd.Series:
    """The last step each building of the first step reaches (for mapping where buildings are lost).
    `building` defaults to the building ID column in config.yaml."""
    building = building or building_id_field()
    names = list(steps)
    ids = steps[names[0]][building].astype(str).drop_duplicates()
    reached = pd.Series(names[0], index=ids.values)
    for name in names[1:]:
        present = set(steps[name][building].astype(str))
        reached[reached.index.isin(present) & (reached == names[names.index(name) - 1])] = name
    return reached

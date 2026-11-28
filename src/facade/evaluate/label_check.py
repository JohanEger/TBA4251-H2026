"""Blind check of SEFRAK labels against the facades visible in the images (#21).

A stratified sample of buildings is drawn once and saved. For each building, all kept
images are shown without the label, and the reviewer records the material they see.
Agreement with the SEFRAK label is computed afterwards, so the label cannot influence
the judgement.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

MATERIALS = {"t": "timber", "r": "render", "m": "masonry", "o": "other", "c": "cannot_tell"}
COLUMNS = ["bygningsnummer", "label", "visible", "note", "reviewed_at"]


def draw_sample(buildings: pd.DataFrame, n_per_class: dict, seed: int,
                building: str = "bygningsnummer") -> pd.DataFrame:
    """Stratified random sample of buildings. Classes with fewer buildings are taken whole."""
    parts = []
    for label, n in n_per_class.items():
        pool = buildings[buildings["label"] == label].drop_duplicates(building)
        parts.append(pool.sample(min(n, len(pool)), random_state=seed))
    sample = pd.concat(parts)[[building, "label"]]
    sample = sample.sample(frac=1, random_state=seed)  # mix classes so the order gives nothing away
    for col in ("visible", "note", "reviewed_at"):
        sample[col] = ""
    return sample.reset_index(drop=True)


def parse_material(text: str) -> tuple[str, str] | str:
    """('timber', 'note') from input like 't' or 'o eternit plates'.

    Returns 'quit' for q and 'undo' for u. Raises ValueError for anything else.
    """
    text = text.strip()
    if text.lower() in ("q", "quit"):
        return "quit"
    if text.lower() in ("u", "undo"):
        return "undo"
    if not text:
        raise ValueError("Empty input. Type t, r, m, o or c")
    code, _, note = text.partition(" ")
    if code.lower() not in MATERIALS:
        raise ValueError(f"Start with t (timber), r (render), m (masonry), o (other) or c (cannot tell): {text!r}")
    return MATERIALS[code.lower()], note.strip()


def load_check(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"bygningsnummer": str, "visible": str, "note": str}, keep_default_na=False)


def record(path: Path | str, building_id: str, visible: str, note: str) -> None:
    """Save the judgement for one building."""
    df = load_check(path)
    i = df.index[df["bygningsnummer"] == str(building_id)]
    df.loc[i, ["visible", "note", "reviewed_at"]] = [visible, note, datetime.now().isoformat(timespec="seconds")]
    df.to_csv(path, index=False)


def clear(path: Path | str, building_id: str) -> None:
    """Remove the judgement for one building (undo)."""
    df = load_check(path)
    df.loc[df["bygningsnummer"] == str(building_id), ["visible", "note", "reviewed_at"]] = ""
    df.to_csv(path, index=False)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Share and 95% Wilson interval."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return p, centre - half, centre + half


def disagreement(check: pd.DataFrame, population: pd.Series | None = None) -> pd.DataFrame:
    """Disagreement rate per class among buildings where the material could be judged.

    `population` gives the number of buildings per class in the full dataset. If given,
    an overall rate is added, weighted by class so the oversampled minority classes do
    not dominate it, with a normal-approximation interval.
    """
    judged = check[check["visible"].isin(["timber", "render", "masonry", "other"])]
    rows = {}
    for label, g in judged.groupby("label"):
        k, n = int((g["visible"] != label).sum()), len(g)
        p, lo, hi = wilson(k, n)
        rows[label] = {"judged": n, "cannot tell": int(((check["label"] == label)
                                                         & (check["visible"] == "cannot_tell")).sum()),
                       "disagree": k, "rate": p, "low": lo, "high": hi}
    out = pd.DataFrame(rows).T
    if population is not None:
        w = population.reindex(out.index).astype(float)
        w = w / w.sum()
        p = (w * out["rate"]).sum()
        se = np.sqrt((w ** 2 * out["rate"] * (1 - out["rate"]) / out["judged"]).sum())
        out.loc["overall (weighted)"] = {"judged": out["judged"].sum(), "cannot tell": out["cannot tell"].sum(),
                                         "disagree": out["disagree"].sum(), "rate": p,
                                         "low": max(0.0, p - 1.96 * se), "high": min(1.0, p + 1.96 * se)}
    return out

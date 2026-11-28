"""Joining predictions with image metadata and the label check, and summarising errors."""

from __future__ import annotations

import numpy as np
import pandas as pd

BINARY = {"timber": "timber", "render": "non-timber", "masonry": "non-timber"}
META_COLUMNS = ["camera_type", "distance_m", "angle_deg", "captured", "username", "image_url",
                "building_score"]

def to_binary(labels: pd.Series) -> pd.Series:
    """Timber or non-timber, and missing for anything else (cannot_tell, other)."""
    return labels.map(BINARY)

def wilson(k, n, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a proportion k / n."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

def error_rates(df: pd.DataFrame, by: str, wrong: str = "wrong") -> pd.DataFrame:
    """Number of rows, errors, error rate and Wilson 95% interval per group."""
    out = df.groupby(by, observed=True)[wrong].agg(n="size", errors="sum")
    out["rate"] = out["errors"] / out["n"]
    out["low"], out["high"] = wilson(out["errors"], out["n"])
    return out

def add_image_metadata(images: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Image predictions with camera type, distance, facade angle, capture year, photographer
    and link from the image table."""
    cols = ["image_id"] + [c for c in META_COLUMNS if c in meta.columns]
    out = images.merge(meta[cols].astype({"image_id": str}), on="image_id", how="left",
                       validate="one_to_one")
    out["year"] = pd.to_datetime(out["captured"]).dt.year
    return out

def label_check_table(buildings: pd.DataFrame, check: pd.DataFrame, building: str,
                      binary: bool = True) -> pd.DataFrame:
    """Checked buildings with the SEFRAK label (`true`), the blind judgement (`visible`) and
    the prediction, and whether each pair agrees. `visible` is missing where the facade
    could not be judged."""
    c = check[[building, "visible", "note"]].astype({building: str})
    t = buildings.merge(c, on=building, how="inner", validate="one_to_one")
    if binary:
        t["visible"] = to_binary(t["visible"])
    else:
        t["visible"] = t["visible"].where(t["visible"].isin(set(t["true"])))
    judged = t["visible"].notna()
    t["label_agrees"] = (t["true"] == t["visible"]).astype("boolean").where(judged)
    t["model_vs_label"] = t["pred"] == t["true"]
    t["model_vs_visible"] = (t["pred"] == t["visible"]).astype("boolean").where(judged)
    t["mixed"] = t["note"].fillna("").str.contains("mixed")
    return t

def error_source(t: pd.DataFrame) -> pd.Series:
    """For checked buildings where the prediction differs from SEFRAK, whether today's facade
    looks like the prediction (label error), like the SEFRAK label (model error), like
    neither, or could not be judged."""
    wrong = t[~t["model_vs_label"]]
    kind = np.select([wrong["visible"].isna(), wrong["visible"] == wrong["pred"],
                      wrong["visible"] == wrong["true"]],
                     ["cannot tell", "label error", "model error"], "neither")
    return pd.Series(kind, index=wrong.index, name="source")

def prob_of_pred(df: pd.DataFrame) -> np.ndarray:
    """Probability of the predicted class, from the p_<class> columns."""
    cols = [c for c in df.columns if c.startswith("p_")]
    classes = [c[2:] for c in cols]
    idx = np.array([classes.index(c) for c in df["pred"]], dtype=int)
    return df[cols].to_numpy()[np.arange(len(df)), idx]

def confident(buildings: pd.DataFrame, n: int, correct: bool = False) -> pd.DataFrame:
    """The `n` buildings per SEFRAK class with the highest probability for the predicted
    class, among wrong predictions (default) or correct ones."""
    b = buildings.assign(p_pred=prob_of_pred(buildings))
    b = b[(b["pred"] == b["true"]) == correct]
    return (b.sort_values("p_pred", ascending=False).groupby("true", sort=True).head(n)
            .sort_values(["true", "p_pred"], ascending=[True, False]))

"""Map SEFRAK codes to material classes.

The mapping is defined in config.yaml under `labels:` and follows decisions
D8-D11 in docs/decisions.md:
  - each class lists the `fasade` codes (rubrikk 20) that belong to it
  - buildings without cladding (`fasade` 10) get their class from `yttervegg`
  - every other code, and missing values, are excluded (label = None)
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import geopandas as gpd
import pandas as pd

CLASSES = ["timber", "render", "masonry"]
BINARY = {"timber": "timber", "render": "non-timber", "masonry": "non-timber"}  # D18

_CODE_RE = re.compile(r"^\s*(\d{2})\b")

def parse_code(value: Any) -> int | None:
    """Two-digit SEFRAK code from an int, float or string, or None if missing/invalid."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if value != value:  # NaN
            return None
        code = int(value)
        return code if 10 <= code <= 99 else None
    match = _CODE_RE.match(str(value))
    return int(match.group(1)) if match else None

def build_lookup(class_codes: Mapping[str, list[int]]) -> dict[int, str]:
    """Invert {class: [codes]} to {code: class}, refusing codes listed under two classes."""
    lookup: dict[int, str] = {}
    for name, codes in class_codes.items():
        for code in codes:
            if code in lookup:
                raise ValueError(f"Code {code} is listed under both '{lookup[code]}' and '{name}'")
            lookup[code] = name
    return lookup

class LabelMapper:
    """Assigns a class from a `fasade` code and, for uncladded buildings, a `yttervegg` code."""

    def __init__(self, labels_cfg: Mapping[str, Any]):
        self.facade_lookup = build_lookup(labels_cfg["fasade"])
        self.uncladded_code = int(labels_cfg["uncladded_code"])
        self.wall_lookup = build_lookup(labels_cfg["uncladded_by_wall"])

    def assign(self, facade: Any, wall: Any) -> str | None:
        f = parse_code(facade)
        if f is None:
            return None
        if f == self.uncladded_code:
            w = parse_code(wall)
            return self.wall_lookup.get(w) if w is not None else None
        return self.facade_lookup.get(f)

def add_labels(gdf: gpd.GeoDataFrame, labels_cfg: Mapping[str, Any],
            facade_field: str, wall_field: str) -> gpd.GeoDataFrame:
    """Add parsed `facade_code`, `wall_code` and `label` columns (missing label = excluded)."""

    mapper = LabelMapper(labels_cfg)
    out = gdf.copy()
    out["facade_code"] = out[facade_field].map(parse_code).astype("Int64")
    out["wall_code"] = out[wall_field].map(parse_code).astype("Int64")
    out["label"] = [mapper.assign(f, w) for f, w in zip(out[facade_field], out[wall_field])]
    return out

def one_record_per_building(gdf: gpd.GeoDataFrame, id_field: str) -> gpd.GeoDataFrame:
    """Merge records sharing a building number (decision D11).

    Records without a facade code are ignored. If the remaining records all have the
    same (non-excluded) label, one is kept; otherwise the building is excluded.
    """
    with_code = gdf[gdf["facade_code"].notna()]
    grouped = with_code.groupby(id_field)["label"]
    all_labelled = grouped.agg(lambda s: s.notna().all())
    n_labels = grouped.nunique()
    consistent = all_labelled[all_labelled & (n_labels == 1)].index
    kept = with_code[with_code[id_field].isin(consistent)]
    return kept.drop_duplicates(subset=id_field, keep="first").reset_index(drop=True)

def class_summary(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Count and share per label, excluded records shown as '(excluded)'."""
    counts = gdf["label"].fillna("(excluded)").value_counts()
    return pd.DataFrame({"n": counts, "share": (counts / counts.sum()).round(3)})

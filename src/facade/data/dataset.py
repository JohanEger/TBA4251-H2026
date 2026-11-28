"""One table of kept images with labels and building coordinates."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

CLASSES = ["timber", "render", "masonry"]

def as_id(s: pd.Series) -> pd.Series:
    """IDs as strings, without a trailing .0 if they were read as numbers."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype("Int64").astype(str)
    return s.astype(str)


def build_dataset(images: pd.DataFrame, buildings: gpd.GeoDataFrame, upside_down,
                  crs: str, building: str = "bygningsnummer") -> pd.DataFrame:
    """Kept images with label, binary label (D18), upside-down flag and building
    coordinates in `crs` (polygons reduced to their centroid)."""
    img = pd.DataFrame({"image_id": as_id(images["image_id"]),
                        building: as_id(images[building]),
                        "label": images["label"].values})
    if img["image_id"].duplicated().any():
        raise ValueError("image_id is not unique, an image belongs to more than one building")
    unknown = set(img["label"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown labels {sorted(map(str, unknown))}")
    if (img.groupby(building)["label"].nunique() > 1).any():
        raise ValueError("a building has images with different labels")

    b = buildings.to_crs(crs)
    centre = b.geometry.centroid
    b = pd.DataFrame({building: as_id(b[building]), "x": centre.x.values,
                      "y": centre.y.values}).drop_duplicates(building)

    ds = img.merge(b, on=building, how="left", validate="many_to_one")
    missing = ds["x"].isna()
    if missing.any():
        examples = ds.loc[missing, building].unique()[:5].tolist()
        raise ValueError(f"{missing.sum()} images have no building coordinates, e.g. {examples}")

    ds["binary"] = np.where(ds["label"].eq("timber"), "timber", "non-timber")
    ds["upside_down"] = ds["image_id"].isin({str(i) for i in upside_down})
    return ds[["image_id", building, "label", "binary", "upside_down", "x", "y"]]

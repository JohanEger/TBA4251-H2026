"""Building footprints from FKB-Bygning (decision D14).

FKB-Bygning carries the matrikkel building number, which is the same number as
`bygningsnummer` in SEFRAK, so footprints are joined to SEFRAK buildings directly.
FKB is distributed under the Norge digitalt licence and must be obtained separately.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely


def load_footprints(path: Path | str, layer: str, id_field: str, crs_metric: str) -> gpd.GeoDataFrame:
    """Building polygons with a building number, in 2D, one row per building.

    Polygons without a building number (canopies, attachments such as verandas)
    are dropped. FKB is delivered in EPSG:5972 (UTM 32 + NN2000 heights), whose
    horizontal part is EPSG:25832, so Z is dropped and the CRS set to `crs_metric`.
    Polygons that share a building number are merged.
    """
    gdf = gpd.read_file(path, layer=layer, columns=[id_field])
    return prepare_footprints(gdf, id_field, crs_metric)

def prepare_footprints(gdf: gpd.GeoDataFrame, id_field: str, crs_metric: str) -> gpd.GeoDataFrame:
    """Clean raw footprints (see `load_footprints`). Split out so it can be tested."""
    gdf = gdf[gdf[id_field].notna()].copy()
    gdf[id_field] = pd.to_numeric(gdf[id_field]).astype("int64").astype(str)
    geom = shapely.make_valid(shapely.force_2d(gdf.geometry.values))
    gdf = gpd.GeoDataFrame({id_field: gdf[id_field].to_numpy()}, geometry=geom)
    gdf = gdf.set_crs(crs_metric, allow_override=True)
    gdf = gdf.dissolve(by=id_field, as_index=False)
    return gdf[[id_field, "geometry"]]

def split_by_footprint(buildings: pd.DataFrame, footprints: gpd.GeoDataFrame,
                       id_field: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buildings with and without a footprint, matched on building number (as text)."""
    has = buildings[id_field].astype(str).isin(set(footprints[id_field].astype(str)))
    return buildings[has].copy(), buildings[~has].copy()


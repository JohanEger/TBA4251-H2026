"""Area of Interest (AOI) handling.

The study area is defined once, as a polygon in GeoJSON format (config/aoi_trondheim.geojson).
Everything else is derived from it:
    - the bounding box used for API queries.
    - clipping, so features outside the AOI are removed from the data.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
from shapely.geometry.base import BaseGeometry


def load_aoi(aoi_path: Path | str) -> BaseGeometry:
    """AOI as a single (multi)polygon in WGS84. Multiple features are merged."""
    gdf = gpd.read_file(aoi_path)
    if gdf.empty:
        raise ValueError(f"AOI file {aoi_path} contains no features")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    geom = gdf.to_crs(4326).union_all()
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"AOI must be a polygon, got {geom.geom_type}")
    return geom

def aoi_bbox(aoi: BaseGeometry) -> list[float]:
    """[min_lon, min_lat, max_lon, max_lat] of the AOI."""
    return [float(v) for v in aoi.bounds]

def clip_to_aoi(gdf: gpd.GeoDataFrame, aoi: BaseGeometry) -> gpd.GeoDataFrame:
    """Keep rows whose geometry intersects the AOI."""
    gdf = gdf.to_crs(4326) if gdf.crs is not None else gdf.set_crs(4326)
    return gdf[gdf.intersects(aoi)].reset_index(drop=True)

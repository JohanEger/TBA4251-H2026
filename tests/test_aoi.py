import json

import geopandas as gpd
import pytest
from shapely.geometry import Point

from facade.aoi import aoi_bbox, clip_to_aoi, load_aoi

# L-shaped polygon: its bbox contains a corner that is outside the polygon
L_SHAPE = [[10.0, 63.0], [10.2, 63.0], [10.2, 63.1], [10.1, 63.1],
           [10.1, 63.2], [10.0, 63.2], [10.0, 63.0]]

def write_geojson(path, geometries):
    feats = [{"type": "Feature", "properties": {}, "geometry": g} for g in geometries]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return path

@pytest.fixture
# This fixture returns an AOI that is L-shaped, so its bounding box contains a corner that is outside the polygon.
def l_shape_aoi(tmp_path):
    path = write_geojson(tmp_path / "aoi.geojson",
                         [{"type": "Polygon", "coordinates": [L_SHAPE]}])
    return load_aoi(path)

def test_bbox_from_polygon(l_shape_aoi):
    assert aoi_bbox(l_shape_aoi) == pytest.approx([10.0, 63.0, 10.2, 63.2])

def test_clip_drops_points_outside_polygon_but_inside_bbox(l_shape_aoi):
    pts = gpd.GeoDataFrame({"name": ["inside", "bbox_corner"]},
                           geometry=[Point(10.05, 63.05), Point(10.15, 63.15)], crs=4326)
    assert list(clip_to_aoi(pts, l_shape_aoi)["name"]) == ["inside"]

def test_clip_handles_projected_input(l_shape_aoi):
    pt = gpd.GeoDataFrame(geometry=[Point(10.05, 63.05)], crs=4326).to_crs(25832)
    assert len(clip_to_aoi(pt, l_shape_aoi)) == 1

def test_multiple_features_are_merged(tmp_path):
    def square(x):
        return {"type": "Polygon", "coordinates": [[[x, 63], [x + .1, 63], [x + .1, 63.1],
                                                    [x, 63.1], [x, 63]]]}
    aoi = load_aoi(write_geojson(tmp_path / "aoi.geojson", [square(10.0), square(10.5)]))
    assert aoi.geom_type == "MultiPolygon"

def test_non_polygon_aoi_rejected(tmp_path):
    path = write_geojson(tmp_path / "aoi.geojson",
                         [{"type": "Point", "coordinates": [10.0, 63.0]}])
    with pytest.raises(ValueError, match="must be a polygon"):
        load_aoi(path)

def test_project_aoi_is_valid_trondheim():
    from facade.config import load_config
    aoi = load_aoi(load_config().path("aoi"))
    assert aoi.is_valid
    assert aoi.contains(Point(10.396, 63.427)) # Nidarosdomen


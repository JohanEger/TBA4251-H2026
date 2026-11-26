import numpy as np
import pandas as pd
import pytest
from pyproj import Geod, Transformer

from facade.config import load_config
from facade.imagery.selection import (add_view_geometry, angle_difference, camera_heading,
                                      grid_bearing, limit_per_building, meridian_convergence,
                                      one_per_sequence, prepare_candidates, rank,
                                      select_images, settings_from_config)

CRS = "EPSG:25832"
B = "bygningsnummer"


@pytest.mark.parametrize("dx, dy, expected", [
    (0, 1, 0), (1, 0, 90), (0, -1, 180), (-1, 0, 270), (1, 1, 45), (-1, 1, 315),
])
def test_grid_bearing(dx, dy, expected):
    assert grid_bearing(dx, dy) == pytest.approx(expected)


@pytest.mark.parametrize("a, b, expected", [
    (10, 20, 10), (20, 10, 10), (350, 10, 20), (10, 350, 20),
    (0, 180, 180), (90, 270, 180), (0, 360, 0), (-10, 10, 20), (725, 5, 0),
])
def test_angle_difference(a, b, expected):
    assert angle_difference(a, b) == pytest.approx(expected)


def test_true_bearing_matches_geodesic_azimuth():
    # A grid bearing plus meridian convergence equals the geodesic azimuth (true north)
    x, y = 571333.0, 7035065.0  # Trondheim, east of the UTM 32 central meridian
    df = pd.DataFrame({"cam_x": [x], "cam_y": [y], "computed_compass_angle": [0.0]})
    out = add_view_geometry(df, [x + 20], [y + 20], CRS)
    t = Transformer.from_crs(CRS, 4326, always_xy=True)
    lon0, lat0 = t.transform(x, y)
    lon1, lat1 = t.transform(x + 20, y + 20)
    azimuth = Geod(ellps="GRS80").inv(lon0, lat0, lon1, lat1)[0] % 360
    assert out["bearing_deg"].iloc[0] == pytest.approx(azimuth, abs=0.01)
    assert 1.0 < float(meridian_convergence(x, y, CRS)) < 1.5


def test_view_geometry_without_crs():
    df = pd.DataFrame({"cam_x": [0.0, 0.0], "cam_y": [0.0, 0.0],
                       "computed_compass_angle": [80.0, np.nan], "compass_angle": [0.0, 200.0]})
    out = add_view_geometry(df, [10.0, 10.0], [0.0, 0.0])  # building due east, 10 m
    assert out["bearing_deg"].tolist() == pytest.approx([90, 90])
    assert out["heading_deg"].tolist() == pytest.approx([80, 200])  # computed first, raw as fallback
    assert out["angle_deg"].tolist() == pytest.approx([10, 110])
    assert out["distance_m"].tolist() == pytest.approx([10, 10])


def test_prepare_candidates_joins_on_string_ids():
    import geopandas as gpd
    from shapely.geometry import Point, box
    x0, y0 = 571000.0, 7035000.0  # Trondheim
    buildings = gpd.GeoDataFrame(
        {B: [1, 2], "label": ["timber", "render"]},
        geometry=[Point(x0 + 100, y0), box(x0 - 10, y0 + 90, x0 + 10, y0 + 110)], crs=CRS)
    cand = pd.DataFrame({"id": ["a", "b", "c"], B: ["1", "2", "3"],
                         "cam_x": [x0] * 3, "cam_y": [y0] * 3,
                         "computed_compass_angle": [90.0, 0.0, 0.0]})
    out = prepare_candidates(cand, buildings, B, CRS).set_index("id")
    assert sorted(out.index) == ["a", "b"]                    # building 3 has no label
    assert out.loc["a", "label"] == "timber"
    assert out.loc["a", "distance_m"] == pytest.approx(100)
    assert out.loc["b", "distance_m"] == pytest.approx(100)   # polygon reduced to its centroid
    assert out["angle_deg"].max() < 1.5                       # only meridian convergence remains


def test_camera_heading_missing_both():
    df = pd.DataFrame({"computed_compass_angle": [np.nan], "compass_angle": [np.nan]})
    assert camera_heading(df).isna().all()


def frame(rows):
    """Rows of (image id, building, sequence, angle, distance, captured_at)."""
    df = pd.DataFrame(rows, columns=["id", B, "sequence", "angle_deg", "distance_m", "captured_at"])
    df["camera_type"] = "perspective"
    df["heading_deg"] = 0.0
    return df


def test_rank_frontal_then_closest_then_recent():
    df = frame([
        ("far", 1, "s1", 2.0, 25.0, 100),
        ("oblique", 1, "s2", 18.0, 8.0, 100),
        ("close_old", 1, "s3", 3.0, 12.0, 100),
        ("close_new", 1, "s4", 4.0, 12.0, 200),
    ])
    ids = rank(df, B, angle_bin_deg=5)["id"].tolist()
    # 2-4 deg share a bin, so distance decides, then capture time
    assert ids == ["close_new", "close_old", "far", "oblique"]


def test_rank_without_bins_uses_exact_angle():
    df = frame([("a", 1, "s1", 3.4, 10.0, 0), ("b", 1, "s2", 3.1, 20.0, 0)])
    assert rank(df, B, angle_bin_deg=0)["id"].tolist() == ["b", "a"]


def test_one_per_sequence_keeps_best_ranked():
    df = frame([
        ("s1_worse", 1, "s1", 12.0, 15.0, 0),
        ("s1_best", 1, "s1", 1.0, 15.0, 0),
        ("s2", 1, "s2", 6.0, 15.0, 0),
        ("other_building", 2, "s1", 1.0, 15.0, 0),  # same sequence, different building: kept
    ])
    out = one_per_sequence(rank(df, B, 5), B)
    assert sorted(out["id"]) == ["other_building", "s1_best", "s2"]


def test_limit_per_building():
    df = frame([(f"i{k}", 1, f"s{k}", float(k), 10.0, 0) for k in range(7)]
               + [("j", 2, "t", 1.0, 10.0, 0)])
    out = limit_per_building(rank(df, B, 0), B, 5)
    assert out.groupby(B).size().to_dict() == {1: 5, 2: 1}
    assert out[out[B] == 1]["id"].tolist() == ["i0", "i1", "i2", "i3", "i4"]


SETTINGS = dict(camera_types=["perspective", "fisheye"], min_distance_m=5, max_distance_m=30,
                max_angle_deg=20, angle_bin_deg=5, max_images_per_building=2)


def test_select_images_filters_and_invariants():
    df = frame([
        ("ok1", 1, "s1", 2.0, 15.0, 0),
        ("ok1_same_seq", 1, "s1", 1.0, 16.0, 0),
        ("ok2", 1, "s2", 10.0, 15.0, 0),
        ("ok3", 1, "s3", 15.0, 15.0, 0),   # cut by the limit of 2
        ("too_close", 1, "s4", 1.0, 3.0, 0),
        ("too_far", 1, "s5", 1.0, 31.0, 0),
        ("wide_angle", 1, "s6", 25.0, 15.0, 0),
        ("pano", 2, "s7", 1.0, 15.0, 0),
        ("no_heading", 3, "s8", np.nan, 15.0, 0),
    ])
    df.loc[df["id"] == "pano", "camera_type"] = "spherical"
    df.loc[df["id"] == "no_heading", "heading_deg"] = np.nan
    selected, attrition = select_images(df, B, **SETTINGS)

    assert selected["id"].tolist() == ["ok1", "ok2"]  # same angle bin as ok1_same_seq, but closer
    assert selected["rank"].tolist() == [1, 2]
    assert not selected.duplicated([B, "sequence"]).any()
    assert selected.groupby(B).size().max() <= SETTINGS["max_images_per_building"]
    assert attrition["images"].tolist() == [9, 8, 7, 5, 4, 3, 2]
    assert attrition["buildings"].iloc[-1] == 1

def test_ranked_list_extends_selection():
    df = frame([(f"i{k}", 1, f"s{k}", float(k), 15.0, 0) for k in range(4)]
               + [("dup", 1, "s0", 0.5, 15.0, 0), ("j", 2, "t", 1.0, 15.0, 0)])
    selected, _, ranked = select_images(df, B, **SETTINGS, return_ranked=True)
    assert len(ranked) == 5                                   # all but the sequence duplicate
    assert not ranked.duplicated([B, "sequence"]).any()
    assert ranked[ranked[B] == 1]["rank"].tolist() == [1, 2, 3, 4]
    pd.testing.assert_frame_equal(
        ranked[ranked["rank"] <= SETTINGS["max_images_per_building"]].reset_index(drop=True), selected)

def test_select_images_empty_input():
    selected, attrition = select_images(frame([]), B, **SETTINGS)
    assert selected.empty
    assert attrition["images"].eq(0).all()

@pytest.mark.parametrize("method", ["footprint","point"])
def test_project_config_has_selection_settings(method):
    cfg = load_config()
    assert cfg["selection"]["method"] in ("footprint", "point")
    settings = settings_from_config(cfg, method)
    assert set(settings["camera_types"]) <= {"perspective", "fisheye", "spherical"}
    assert "spherical" not in settings["camera_types"]  # D12
    assert 0 <= settings["min_distance_m"] < settings["max_distance_m"] <= cfg["mapillary"]["search_radius_m"]
    assert 0 < settings["max_angle_deg"] <= 45
    assert settings["max_images_per_building"] >= 1

def test_project_config_has_footprint_settings():
    fp = load_config()["footprints"]
    assert fp["layer"] and fp["id_field"]
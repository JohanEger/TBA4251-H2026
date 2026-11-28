import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from facade.data.footprints import prepare_footprints, split_by_footprint
from facade.imagery.selection import add_facade_geometry, select_images, wall_angle

CRS = "EPSG:25832"
B = "bygningsnummer"


# --- footprints ---------------------------------------------------------------

def test_prepare_footprints_drops_missing_ids_z_and_merges_parts():
    z_square = Polygon([(0, 0, 5), (10, 0, 5), (10, 10, 5), (0, 10, 5)])
    raw = gpd.GeoDataFrame(
        {B: [182138886.0, 182138886.0, np.nan, 25969855.0]},
        geometry=[z_square, box(10, 0, 20, 10), box(50, 50, 52, 52), box(100, 0, 110, 10)],
        crs="EPSG:5972")
    fp = prepare_footprints(raw, B, CRS)
    assert sorted(fp[B]) == ["182138886", "25969855"]       # float IDs as text, missing dropped
    assert fp.crs.to_epsg() == 25832
    assert not fp.geometry.has_z.any()
    merged = fp.set_index(B).geometry["182138886"]
    assert merged.area == pytest.approx(200)                 # two parts merged into one building


def test_split_by_footprint():
    fp = gpd.GeoDataFrame({B: ["1", "2"]}, geometry=[box(0, 0, 1, 1), box(2, 2, 3, 3)], crs=CRS)
    buildings = pd.DataFrame({B: [1, 3], "label": ["timber", "render"]})
    matched, unmatched = split_by_footprint(buildings, fp, B)
    assert matched[B].tolist() == [1]
    assert unmatched[B].tolist() == [3]


# --- wall angle ---------------------------------------------------------------

@pytest.mark.parametrize("heading, expected", [(0, 0), (30, 30), (-45, 45), (80, 80)])
def test_wall_angle_against_horizontal_wall(heading, expected):
    rad = np.radians(heading)
    # point on the south wall (y = 0) of a 10 x 10 square
    assert wall_angle(box(0, 0, 10, 10), 5, 0, np.sin(rad), np.cos(rad)) == pytest.approx(expected)


def test_wall_angle_rotated_building():
    diamond = Polygon([(0, -10), (10, 0), (0, 10), (-10, 0)])  # walls at 45 deg
    assert wall_angle(diamond, -5, -5, 0, 1) == pytest.approx(45)
    assert wall_angle(diamond, -5, -5, np.sin(np.radians(45)), np.cos(np.radians(45))) == pytest.approx(0)


# --- line of sight ------------------------------------------------------------

FOOTPRINTS = gpd.GeoDataFrame(
    {B: ["1", "2", "3"]},
    geometry=[box(0, 20, 10, 30),     # target building, south wall at y = 20
              box(20, 10, 30, 12),    # a low wall-like building south of building 3
              box(20, 20, 30, 30)],   # building 3, hidden behind building 2 from the south
    crs=CRS)


def cameras(rows):
    """Rows of (image id, building, cam_x, cam_y, heading)."""
    return pd.DataFrame(rows, columns=["id", B, "cam_x", "cam_y", "computed_compass_angle"])


def test_line_of_sight_status_distance_and_angle():
    df = cameras([
        ("frontal", "1", 5, 0, 0),         # straight at the south wall, 20 m
        ("oblique", "1", 5, 10, 20),       # hits the south wall at x = 8.6, 20 deg
        ("miss", "1", 5, 0, 90),           # looks east, nothing within 30 m
        ("blocked", "3", 25, 0, 0),        # building 2 is in the way
        ("inside", "1", 5, 25, 0),         # camera stands inside building 1
        ("no_heading", "1", 5, 0, np.nan),
        ("far", "1", 5, -15, 0),           # wall is 35 m away, beyond range
    ])
    out = add_facade_geometry(df, FOOTPRINTS, B, max_range_m=30).set_index("id")
    assert out["hit_status"].to_dict() == {
        "frontal": "target", "oblique": "target", "miss": "none", "blocked": "other",
        "inside": "inside", "no_heading": "no heading", "far": "none"}
    assert out.loc["frontal", "distance_m"] == pytest.approx(20)
    assert out.loc["frontal", "angle_deg"] == pytest.approx(0)
    assert out.loc["oblique", "angle_deg"] == pytest.approx(20)
    assert out.loc["oblique", "distance_m"] == pytest.approx(10 / np.cos(np.radians(20)))
    assert out.loc["blocked", "hit_building"] == "2"
    assert np.isnan(out.loc["blocked", "distance_m"])     # distance and angle only for the target
    assert np.isnan(out.loc["blocked", "angle_deg"])


def test_line_of_sight_uses_grid_north():
    # In Trondheim, true north is ~1.3 deg west of grid north, so a heading of 0 (true)
    # points slightly west on the grid. A heading equal to the convergence points due grid north.
    from facade.imagery.selection import meridian_convergence
    x0, y0 = 571000.0, 7035000.0
    fp = gpd.GeoDataFrame({B: ["1"]}, geometry=[box(x0 - 10, y0 + 20, x0 + 10, y0 + 30)], crs=CRS)
    gamma = float(meridian_convergence(x0, y0 + 20, CRS))
    df = cameras([("a", "1", x0, y0, gamma), ("b", "1", x0, y0, 0.0)])
    out = add_facade_geometry(df, fp, B, crs_metric=CRS).set_index("id")
    assert out.loc["a", "angle_deg"] == pytest.approx(0, abs=0.01)
    assert out.loc["b", "angle_deg"] == pytest.approx(gamma, abs=0.01)


def test_select_images_keeps_only_target_hits():
    df = cameras([("frontal", "1", 5, 0, 0), ("blocked", "3", 25, 0, 0), ("oblique", "1", 5, 10, 20)])
    df["sequence"], df["camera_type"], df["captured_at"] = ["s1", "s2", "s3"], "perspective", 0
    geo = add_facade_geometry(df, FOOTPRINTS, B)
    selected, attrition = select_images(
        geo, B, camera_types=["perspective"], min_distance_m=3, max_distance_m=30,
        max_angle_deg=30, angle_bin_deg=5, max_images_per_building=5, hit_column="hit_status")
    assert selected["id"].tolist() == ["frontal", "oblique"]
    assert "line of sight hits building" in attrition["step"].tolist()

def test_camera_deep_inside_large_building():
    big = gpd.GeoDataFrame({B: ["9"]}, geometry=[box(-100, -100, 100, 100)], crs=CRS)
    df = cameras([("deep", "9", 0, 0, 0)])  # 30 m line never reaches the edge
    out = add_facade_geometry(df, big, B, max_range_m=30, inside_tolerance_m=2.5)
    assert out["hit_status"].tolist() == ["inside"]
    assert np.isnan(out["angle_deg"]).all()

def test_camera_just_inside_is_moved_out():
    # Camera 0.5 m inside building 2 (y 10-12), looking north at building 3
    df = cameras([("near_wall", "3", 25, 11.5, 0)])
    strict = add_facade_geometry(df, FOOTPRINTS, B).iloc[0]
    tolerant = add_facade_geometry(df, FOOTPRINTS, B, inside_tolerance_m=2.5).iloc[0]
    assert strict["hit_status"] == "inside"
    assert tolerant["hit_status"] == "target"
    assert tolerant["snapped"]
    assert tolerant["distance_m"] == pytest.approx(20 - 12.1)

def test_fan_finds_building_beside_the_centre():
    # Camera at (-5, 0) looks 45 deg east: the central line passes east of building 1.
    # Lines 10 deg or more to the left hit its south wall (x <= 10 at y = 20).
    df = cameras([("side", "1", -5, 0, 45)])
    single = add_facade_geometry(df, FOOTPRINTS, B).iloc[0]
    fan = add_facade_geometry(df, FOOTPRINTS, B, fan_half_width_deg=20, fan_step_deg=2.5).iloc[0]
    assert single["hit_status"] in ("none", "other")
    assert fan["hit_status"] == "target"
    assert fan["offset_deg"] < 0                       # line used is left of centre
    # the line closest to the centre that still hits building 1
    x_hit = -5 + 20 * np.tan(np.radians(45 + fan["offset_deg"]))
    assert 0 <= x_hit <= 10
    assert fan["offset_deg"] == pytest.approx(-10)
    assert fan["angle_deg"] == pytest.approx(35)
    assert fan["bearing_deg"] == pytest.approx(35)

def test_fan_does_not_see_through_buildings():
    # Building 3 is fully hidden behind building 2 from (25, 0) within +-10 deg
    df = cameras([("blocked", "3", 25, 0, 0)])
    out = add_facade_geometry(df, FOOTPRINTS, B, fan_half_width_deg=10, fan_step_deg=2.5).iloc[0]
    assert out["hit_status"] == "other"
    assert out["hit_building"] == "2"

def test_short_step_in_outline_does_not_count_as_frontal():
    # South facade along y = 0 with a 0.5 m deep, 1 m wide step at x = 10-11.
    stepped = Polygon([(0, 0), (10, 0), (10, -0.5), (11, -0.5), (11, 0), (20, 0), (20, 10), (0, 10)])
    # A line running east along the facade (heading 90) hits the step's west edge head-on
    assert wall_angle(stepped, 10, -0.25, 1, 0) == pytest.approx(0)
    assert wall_angle(stepped, 10, -0.25, 1, 0, min_length_m=2) == pytest.approx(90)
    # Frontal views of the facade itself are unaffected
    assert wall_angle(stepped, 5, 0, 0, 1, min_length_m=2) == pytest.approx(0)


def test_min_wall_length_falls_back_on_tiny_buildings():
    tiny = box(0, 0, 1, 1)
    assert wall_angle(tiny, 0.5, 0, 0, 1, min_length_m=2) == pytest.approx(0)

import geopandas as gpd
import pytest
from shapely.geometry import Point

from facade.config import load_config
from facade.data.labels import (
    BINARY,
    CLASSES,
    LabelMapper,
    add_labels,
    build_lookup,
    one_record_per_building,
    parse_code,
)

LABELS = {
    "fasade": {
        "timber": [30, 31, 32, 33, 34, 35, 36, 37, 38, 39],
        "render": [50, 51, 54, 59],
        "masonry": [40, 41, 42, 43, 44, 45, 49],
    },
    "uncladded_code": 10,
    "uncladded_by_wall": {"timber": [15], "masonry": [20, 21, 22]},
}

@pytest.mark.parametrize("value, expected", [
    (35, 35), ("35", 35), (" 35", 35), (35.0, 35),
    ("33 Horisontalt trepanel", 33),
    (None, None), ("", None), (float("nan"), None), ("abc", None), (5, None), (True, None),
])
def test_parse_code(value, expected):
    assert parse_code(value) == expected

@pytest.mark.parametrize("facade, wall, expected", [
    ("35", "15", "timber"),
    ("51", "20", "render"),
    ("50", "20", "render"),     # D8: unspecified cement-based -> render
    ("40", "20", "masonry"),    # D9: unspecified stone -> masonry
    ("10", "15", "timber"),     # D10: uncladded log building
    ("10", "22", "masonry"),    # D10: uncladded brick
    ("10", "17", None),         # D10: uncladded timber framing excluded
    ("10", None, None),
    ("53", "20", None),         # eternit not a class
    ("90", "15", None),
    (None, "15", None),
])
def test_assign(facade, wall, expected):
    assert LabelMapper(LABELS).assign(facade, wall) == expected


def test_code_in_two_classes_is_rejected():
    with pytest.raises(ValueError, match="both"):
        build_lookup({"a": [30], "b": [30]})


def make(rows):
    return gpd.GeoDataFrame(
        rows, columns=["bnr", "fasade", "yttervegg"],
        geometry=[Point(10.4, 63.4)] * len(rows), crs=4326)


def labelled(rows):
    return add_labels(make(rows), LABELS, "fasade", "yttervegg")


def test_add_labels_columns():
    out = labelled([[1, "35", "15"], [2, None, None]])
    assert out["label"].iloc[0] == "timber"
    assert out["label"].isna().iloc[1]
    assert out["facade_code"].isna().tolist() == [False, True]


def test_duplicates_with_same_class_are_merged():
    out = one_record_per_building(labelled([[1, "35", "15"], [1, "34", "15"], [2, "51", "20"]]), "bnr")
    assert sorted(out["bnr"]) == [1, 2]


def test_record_without_code_is_ignored():
    out = one_record_per_building(labelled([[1, None, None], [1, "50", "20"]]), "bnr")
    assert list(out["label"]) == ["render"]


def test_conflicting_duplicates_are_excluded():
    out = one_record_per_building(labelled([[1, "35", "15"], [1, "10", "17"], [2, "35", "15"]]), "bnr")
    assert list(out["bnr"]) == [2]


def test_buildings_with_only_excluded_codes_are_dropped():
    out = one_record_per_building(labelled([[1, "90", "15"], [2, "35", "15"]]), "bnr")
    assert list(out["bnr"]) == [2]

def real_mapper():
    return LabelMapper(load_config()["labels"])


def test_project_config_is_valid():
    real_mapper()  # raises if a code is listed under two classes or a key is missing


@pytest.mark.parametrize("facade, wall, expected", [
    ("50", "20", "render"),    # D8
    ("40", "20", "masonry"),   # D9
    ("10", "15", "timber"),    # D10
    ("10", "22", "masonry"),   # D10
    ("10", "17", None),        # D10
    ("53", "20", None),        # eternit is not a class
])
def test_project_config_matches_decisions(facade, wall, expected):
    assert real_mapper().assign(facade, wall) == expected


def test_classes_match_config_and_binary_mapping():
    assert set(CLASSES) == set(load_config()["labels"]["fasade"])
    assert list(BINARY) == CLASSES
    assert BINARY["timber"] == "timber" and {BINARY[c] for c in CLASSES if c != "timber"} == {"non-timber"}

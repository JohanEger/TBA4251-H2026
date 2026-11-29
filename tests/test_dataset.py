import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

from facade.config import load_config
from facade.data.dataset import build_dataset

CRS = "EPSG:25832"
B = "bygningsnummer"


def buildings():
    return gpd.GeoDataFrame({B: [1, 2, 3]},
                            geometry=[Point(10.39, 63.43), Point(10.40, 63.43), Point(10.41, 63.43)],
                            crs=4326)


def images(ids, blds, labels):
    return pd.DataFrame({"image_id": ids, B: blds, "label": labels})


def test_build_dataset_building_column_defaults_to_config():
    ds = build_dataset(images(["a"], ["1"], ["timber"]), buildings(), set(), CRS)
    assert load_config()["sefrak"]["building_id_field"] in ds.columns


def test_build_dataset_labels_flags_and_coordinates():
    ds = build_dataset(images(["a", "b", "c"], ["1", "2", "2"], ["timber", "render", "render"]),
                       buildings(), {"b"}, CRS, B)
    assert ds.columns.tolist() == ["image_id", B, "label", "binary", "upside_down", "x", "y"]
    assert ds["binary"].tolist() == ["timber", "non-timber", "non-timber"]
    assert ds["upside_down"].tolist() == [False, True, False]
    assert ds.loc[ds[B] == "2", "x"].nunique() == 1
    assert 5.5e5 < ds["x"].iloc[0] < 5.8e5 and 7.0e6 < ds["y"].iloc[0] < 7.1e6  # UTM 32N, Trondheim


def test_numeric_ids_match_string_ids():
    ds = build_dataset(images([111, 222], [1.0, 3.0], ["timber", "masonry"]), buildings(), {111}, CRS, B)
    assert ds[B].tolist() == ["1", "3"]
    assert ds["upside_down"].tolist() == [True, False]


def test_polygon_reduced_to_centroid():
    b = gpd.GeoDataFrame({B: ["1"]}, geometry=[box(0, 0, 10, 20)], crs=CRS)
    ds = build_dataset(images(["a"], ["1"], ["timber"]), b, set(), CRS, B)
    assert (ds["x"].iloc[0], ds["y"].iloc[0]) == pytest.approx((5, 10))


@pytest.mark.parametrize("ids, blds, labels, match", [
    (["a"], ["9"], ["timber"], "no building coordinates"),
    (["a", "a"], ["1", "2"], ["timber", "render"], "not unique"),
    (["a"], ["1"], ["glass"], "unknown labels"),
    (["a", "b"], ["1", "1"], ["timber", "render"], "different labels"),
])
def test_invalid_input_raises(ids, blds, labels, match):
    with pytest.raises(ValueError, match=match):
        build_dataset(images(ids, blds, labels), buildings(), set(), CRS, B)

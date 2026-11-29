import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from facade.data.sefrak import FASADE_NAMES, code_counts, exclude_removed, fill_rate


def make_gdf(**columns):
    n = len(next(iter(columns.values())))
    return gpd.GeoDataFrame(columns, geometry=[Point(10.4, 63.4)] * n, crs=4326)


def test_exclude_removed_drops_status_zero():
    gdf = make_gdf(sefrakStatus=[0, 1, 2, 0])
    assert list(exclude_removed(gdf, "sefrakStatus", 0)["sefrakStatus"]) == [1, 2]


def test_exclude_removed_handles_string_codes():
    gdf = make_gdf(sefrakStatus=["0", "1", "2"])
    assert len(exclude_removed(gdf, "sefrakStatus", 0)) == 2


def test_fill_rate_counts_empty_strings_as_missing():
    gdf = make_gdf(fasade=[33, None, "", 44])
    row = fill_rate(gdf, ["fasade"]).iloc[0]
    assert row["filled"] == 2
    assert row["share"] == 0.5


def test_fill_rate_reports_missing_field():
    gdf = make_gdf(fasade=[33])
    assert fill_rate(gdf, ["finnes_ikke"]).iloc[0]["filled"] == 0


def test_code_counts_with_names_and_missing():
    out = code_counts(pd.Series([33, 33, 44, None]), FASADE_NAMES)
    assert out.loc[out["code"] == 33, "n"].item() == 2
    assert out.loc[out["code"] == 33, "name"].item() == FASADE_NAMES[33]
    assert out["n"].sum() == 4
    assert "(missing)" in out["name"].tolist()

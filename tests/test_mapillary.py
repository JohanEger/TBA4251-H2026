"""Tests for the Mapillary client using a fake session (no network)."""

import pytest
from pyproj import Transformer
from shapely.geometry import Point

from facade.imagery.mapillary import MapillaryClient, images_frame

CRS = "EPSG:25832"
CENTRE = Point(569_900, 7_034_300)   # central Trondheim in UTM 32N
to_wgs = Transformer.from_crs(CRS, 4326, always_xy=True)


class FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self.payload, self.text = status, payload or {"data": []}, text

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return self.responses.pop(0)


def record(id_, dx, dy, user="alice"):
    lon, lat = to_wgs.transform(CENTRE.x + dx, CENTRE.y + dy)
    return {"id": id_, "captured_at": 1_700_000_000_000, "camera_type": "perspective",
            "computed_geometry": {"type": "Point", "coordinates": [lon, lat]},
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "creator": {"id": "1", "username": user}}


def client(tmp_path, responses):
    session = FakeSession(responses)
    return MapillaryClient("TOKEN", tmp_path, CRS, session=session), session


def test_bbox_is_a_square_of_the_given_radius(tmp_path):
    c, _ = client(tmp_path, [])
    lon0, lat0, lon1, lat1 = map(float, c.bbox_around(CENTRE, 30).split(","))
    to_m = Transformer.from_crs(4326, CRS, always_xy=True)
    x0, y0 = to_m.transform(lon0, lat0)
    x1, y1 = to_m.transform(lon1, lat1)
    assert x1 - x0 == pytest.approx(60, abs=0.5)
    assert y1 - y0 == pytest.approx(60, abs=0.5)


def test_responses_are_cached(tmp_path):
    c, session = client(tmp_path, [FakeResponse(payload={"data": [record("a", 5, 0)]})])
    first = c.images_near("b1", CENTRE, 30)
    second = c.images_near("b1", CENTRE, 30)
    assert first == second
    assert len(session.calls) == 1


def test_creator_field_dropped_if_rejected(tmp_path):
    c, session = client(tmp_path, [
        FakeResponse(status=400, text="InvalidFieldError: creator"),
        FakeResponse(payload={"data": []}),
    ])
    c.images_near("b1", CENTRE, 30)
    assert "creator" in session.calls[0]["fields"]
    assert "creator" not in session.calls[1]["fields"]


def test_retries_on_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("facade.imagery.mapillary.time.sleep", lambda s: None)
    c, session = client(tmp_path, [FakeResponse(status=429), FakeResponse(payload={"data": []})])
    assert c.images_near("b1", CENTRE, 30) == []
    assert len(session.calls) == 2


def test_images_frame_distance_attribution_and_radius():
    recs = [record("near", 10, 0), record("corner", 28, 28, user=None)]
    df = images_frame(recs, CENTRE, CRS, radius_m=30)
    assert list(df["id"]) == ["near"]           # corner is ~40 m away, outside the circle
    assert df.loc[0, "distance_m"] == pytest.approx(10, abs=0.1)
    assert df.loc[0, "username"] == "alice"
    assert df.loc[0, "image_url"].endswith("pKey=near")


def test_images_frame_empty():
    assert images_frame([], CENTRE, CRS).empty

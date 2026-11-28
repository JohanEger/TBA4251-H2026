"""Tests for the OGC API client using a fake session (no network)."""

import json

import pytest

from facade.data.ogc_api import OgcFeaturesClient, save_geojson

BASE = "https://example.org/api"


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    """Returns canned responses keyed on URL and records the calls made."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params))
        return FakeResponse(self.routes[url])


def feature(i):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [10.4, 63.4]},
            "properties": {"id": i}}


def test_items_follows_next_links():
    items = f"{BASE}/collections/bygninger/items"
    page2 = f"{items}?offset=2"
    session = FakeSession({
        items: {"features": [feature(1), feature(2)],
                "links": [{"rel": "next", "href": page2}]},
        page2: {"features": [feature(3)], "links": [{"rel": "self", "href": page2}]},
    })
    client = OgcFeaturesClient(BASE, session=session)
    feats = client.items("bygninger", bbox=[10.0, 63.1, 10.7, 63.5], page_size=2)

    assert [f["properties"]["id"] for f in feats] == [1, 2, 3]
    assert session.calls[0][1]["bbox"] == "10.0,63.1,10.7,63.5"
    assert session.calls[1] == (page2, None)


def test_items_stops_on_empty_page():
    items = f"{BASE}/collections/c/items"
    session = FakeSession({items: {"features": [],
                                   "links": [{"rel": "next", "href": items}]}})
    assert OgcFeaturesClient(BASE, session=session).items("c") == []


def test_find_collection_by_name():
    session = FakeSession({f"{BASE}/collections": {"collections": [
        {"id": "omraader", "title": "Områder"},
        {"id": "sefrak_bygninger", "title": "SEFRAK-bygninger"},
    ]}})
    client = OgcFeaturesClient(BASE, session=session)
    assert client.find_collection() == "sefrak_bygninger"
    with pytest.raises(ValueError, match="not found"):
        client.find_collection("finnes_ikke")


def test_save_geojson_creates_folders(tmp_path):
    out = save_geojson([feature(1)], tmp_path / "x" / "f.geojson")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == 1

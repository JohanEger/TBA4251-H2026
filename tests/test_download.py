import io

import numpy as np
import pandas as pd
import pytest
import requests
from PIL import Image

from facade.config import load_config
from facade.imagery.download import LICENCE, attribution_manifest, download_ranked
from facade.imagery.mapillary import MapillaryClient
from facade.imagery.quality import grey_stats, is_faulty

B = "bygningsnummer"


def jpeg(kind="facade"):
    """JPEG bytes. 'facade' has texture, 'black' is a black frame."""
    rng = np.random.default_rng(0)
    arr = np.zeros((32, 32, 3), np.uint8) if kind == "black" else rng.integers(40, 220, (32, 32, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


class FakeResponse:
    def __init__(self, status=200, content=b"", payload=None):
        self.status_code, self.content, self._payload = status, content, payload or {}
        self.text = str(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


class FakeSession:
    """Answers from a dict {url: [responses]}; the last response repeats."""

    def __init__(self, routes):
        self.routes, self.headers, self.calls = routes, {}, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        answers = self.routes[url]
        return answers.pop(0) if len(answers) > 1 else answers[0]


def client(routes, tmp_path):
    return MapillaryClient("TOKEN", tmp_path / "cache", "EPSG:25832",
                           session=FakeSession(routes), max_retries=2)


def graph(image_id):
    return f"https://graph.mapillary.com/{image_id}"


# --- client -------------------------------------------------------------------

def test_download_uses_stored_url_without_token(tmp_path):
    c = client({"https://cdn/a": [FakeResponse(content=jpeg())]}, tmp_path)
    assert c.download_image("1", tmp_path / "1.jpg", url="https://cdn/a") is True
    assert (tmp_path / "1.jpg").read_bytes() == jpeg()
    assert c.session.calls[0]["headers"] == {"Authorization": None}  # token not sent to the CDN
    assert not list(tmp_path.glob("*.part"))


def test_expired_url_is_refreshed(tmp_path):
    c = client({
        "https://cdn/old": [FakeResponse(403)],
        graph("1"): [FakeResponse(payload={"thumb_1024_url": "https://cdn/new"})],
        "https://cdn/new": [FakeResponse(content=jpeg())],
    }, tmp_path)
    assert c.download_image("1", tmp_path / "1.jpg", url="https://cdn/old")
    assert [k["url"] for k in c.session.calls] == ["https://cdn/old", graph("1"), "https://cdn/new"]
    assert c.session.calls[1]["params"] == {"fields": "thumb_1024_url"}
    assert c.session.calls[1]["headers"] is None  # graph API call keeps the token


def test_missing_url_fetches_fresh_one(tmp_path):
    c = client({graph("1"): [FakeResponse(payload={"thumb_1024_url": "https://cdn/new"})],
                "https://cdn/new": [FakeResponse(content=jpeg())]}, tmp_path)
    assert c.download_image("1", tmp_path / "1.jpg", url=float("nan"))


def test_existing_file_is_not_downloaded(tmp_path):
    (tmp_path / "1.jpg").write_bytes(b"old")
    c = client({}, tmp_path)
    assert c.download_image("1", tmp_path / "1.jpg", url="https://cdn/a") is False
    assert c.session.calls == []


def test_server_errors_are_retried(tmp_path, monkeypatch):
    monkeypatch.setattr("facade.imagery.mapillary.time.sleep", lambda s: None)
    c = client({"https://cdn/a": [FakeResponse(503), FakeResponse(429), FakeResponse(content=jpeg())]}, tmp_path)
    assert c.download_image("1", tmp_path / "1.jpg", url="https://cdn/a")
    assert len(c.session.calls) == 3


def test_persistent_error_raises_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr("facade.imagery.mapillary.time.sleep", lambda s: None)
    c = client({"https://cdn/a": [FakeResponse(500)]}, tmp_path)
    with pytest.raises(requests.HTTPError):
        c.download_image("1", tmp_path / "1.jpg", url="https://cdn/a")
    assert not list(tmp_path.glob("1.jpg*"))


# --- quality ------------------------------------------------------------------

def test_grey_stats_and_faulty(tmp_path):
    (tmp_path / "ok.jpg").write_bytes(jpeg())
    (tmp_path / "black.jpg").write_bytes(jpeg("black"))
    assert not is_faulty(*grey_stats(tmp_path / "ok.jpg"), min_brightness=15, min_contrast=5)
    assert is_faulty(*grey_stats(tmp_path / "black.jpg"), min_brightness=15, min_contrast=5)


@pytest.mark.parametrize("mean, std, expected", [
    (100, 40, False), (10, 40, True), (100, 2, True), (15, 5, False),
])
def test_is_faulty_thresholds(mean, std, expected):
    assert is_faulty(mean, std, 15, 5) is expected


# --- download with fallback ---------------------------------------------------

def ranked_frame(rows):
    """Rows of (image id, building, rank)."""
    df = pd.DataFrame(rows, columns=["image_id", B, "rank"])
    df["thumb_1024_url"] = "https://cdn/" + df["image_id"]
    df["username"], df["captured"], df["label"] = "pbb", "2020-01-01", "timber"
    df["image_url"] = "https://www.mapillary.com/app/?pKey=" + df["image_id"]
    return df


SETTINGS = dict(max_per_building=2, size=1024, min_brightness=15, min_contrast=5)


def test_fallback_skips_faulty_and_failed(tmp_path, monkeypatch):
    monkeypatch.setattr("facade.imagery.mapillary.time.sleep", lambda s: None)
    ranked = ranked_frame([("a", 1, 1), ("b", 1, 2), ("c", 1, 3), ("d", 1, 4), ("e", 1, 5),
                           ("f", 2, 1)])
    routes = {
        "https://cdn/a": [FakeResponse(content=jpeg("black"))],   # faulty
        "https://cdn/b": [FakeResponse(500)],                     # fails after retries
        "https://cdn/c": [FakeResponse(content=jpeg())],
        "https://cdn/d": [FakeResponse(content=jpeg())],
        "https://cdn/f": [FakeResponse(content=jpeg())],
    }
    log = download_ranked(ranked, client(routes, tmp_path), tmp_path / "img", B, **SETTINGS)
    assert log.set_index("image_id")["status"].to_dict() == {
        "a": "faulty", "b": "failed", "c": "ok", "d": "ok", "f": "ok"}  # e never tried
    assert sorted(p.name for p in (tmp_path / "img").glob("*")) == ["a.jpg", "c.jpg", "d.jpg", "f.jpg"]

    manifest = attribution_manifest(log)
    assert sorted(manifest["image_id"]) == ["a", "c", "d", "f"]  # every file on disk
    assert (manifest["licence"] == LICENCE).all()


def test_second_run_downloads_nothing(tmp_path):
    ranked = ranked_frame([("a", 1, 1), ("b", 1, 2)])
    routes = {"https://cdn/a": [FakeResponse(content=jpeg())], "https://cdn/b": [FakeResponse(content=jpeg())]}
    first = download_ranked(ranked, client(routes, tmp_path), tmp_path / "img", B, **SETTINGS)
    second_client = client({}, tmp_path)  # any request would raise KeyError in FakeSession
    second = download_ranked(ranked, second_client, tmp_path / "img", B, **SETTINGS)
    assert first["downloaded"].all()
    assert not second["downloaded"].any()
    assert second_client.session.calls == []
    assert (second["status"] == "ok").all()


def test_project_config_has_download_settings():
    dl = load_config()["download"]
    assert dl["thumb_size"] in (256, 1024, 2048)
    assert 0 <= dl["min_brightness"] < 255 and 0 <= dl["min_contrast"] < 128

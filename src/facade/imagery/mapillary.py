"""Mapillary API v4 client for finding images near buildings.

Search squares are built in a metric CRS so the radius is in metres (decision D7),
then converted to WGS84 for the API. Raw API responses are cached as JSON, so a
script can be stopped and restarted without repeating requests.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests
from pyproj import Transformer
from shapely.geometry import Point

GRAPH_URL = "https://graph.mapillary.com"
API_URL = f"{GRAPH_URL}/images"
FIELDS = [
    "id", "captured_at", "camera_type", "is_pano",
    "compass_angle", "computed_compass_angle",
    "geometry", "computed_geometry",
    "width", "height", "thumb_1024_url", "sequence",
    "creator",  # photographer, needed for CC BY-SA attribution
]
RETRY_STATUS = {429, 500, 502, 503, 504}
EXPIRED_STATUS = {403, 404, 410}  # signed thumbnail URLs expire after a few weeks

class MapillaryClient:
    def __init__(self, token: str, cache_dir: Path | str, crs_metric: str,
                session: requests.Session | None = None, timeout: float = 30,
                max_retries: int = 3, pause_s: float = 0.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.crs_metric = crs_metric
        self.to_wgs84 = Transformer.from_crs(crs_metric, 4326, always_xy=True)
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"OAuth {token}"
        self.timeout = timeout
        self.max_retries = max_retries
        self.pause_s = pause_s
        self.fields = list(FIELDS)

    def bbox_around(self, point: Point, radius_m: float) -> str:
        """WGS84 bbox string (min_lon,min_lat,max_lon,max_lat) for a square of +-radius_m."""
        lon0, lat0 = self.to_wgs84.transform(point.x - radius_m, point.y - radius_m)
        lon1, lat1 = self.to_wgs84.transform(point.x + radius_m, point.y + radius_m)
        return ",".join(f"{v:.7f}" for v in (lon0, lat0, lon1, lat1))

    def _request(self, bbox: str, limit: int) -> requests.Response:
        for attempt in range(self.max_retries + 1):
            resp = self.session.get(
                API_URL,
                params={"fields": ",".join(self.fields), "bbox": bbox, "limit": limit},
                timeout=self.timeout,
            )
            if resp.status_code == 400 and "creator" in self.fields and "creator" in resp.text:
                # Field not accepted: drop it and retry. Attribution then uses the image link.
                self.fields.remove("creator")
                continue
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp
        resp.raise_for_status()
        return resp

    def images_near(self, key: str, point: Point, radius_m: float, limit: int = 500) -> list[dict]:
        """Raw image records within the square around `point` (metric CRS). Cached per key and radius."""
        cache_file = self.cache_dir / f"{key}_r{radius_m:g}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))
        data = self._request(self.bbox_around(point, radius_m), limit).json().get("data", [])
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        if self.pause_s:
            time.sleep(self.pause_s)
        return data

    def _get(self, url: str, params: dict | None = None, auth: bool = True) -> requests.Response:
        """GET with retries on rate limits and server errors.

        With auth=False the token is not sent, which is used for the image CDN.
        """
        headers = None if auth else {"Authorization": None}  # None removes the session header
        for attempt in range(self.max_retries + 1):
            resp = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                time.sleep(2 ** attempt)
                continue
            return resp
        return resp

    def thumb_url(self, image_id: str, size: int) -> str:
        """Fresh thumbnail URL for one image (size 256, 1024, 2048 or "original")."""
        field = f"thumb_{size}_url"
        resp = self._get(f"{GRAPH_URL}/{image_id}", params={"fields": field})
        resp.raise_for_status()
        return resp.json()[field]

    def image_field(self, image_id: str, field: str):
        """One metadata field for one image from the Graph API (None if not set)."""
        resp = self._get(f"{GRAPH_URL}/{image_id}", params={"fields": field})
        resp.raise_for_status()
        return resp.json().get(field)

    def download_image(self, image_id: str, dest: Path | str, size: int = 1024,
                       url: str | None = None) -> bool:
        """Save one thumbnail to `dest`. Returns False if the file was already there.

        Tries `url` first (e.g. stored in a CSV). If it is missing or has expired,
        a fresh URL is requested. The file is written to a temporary name and then
        renamed, so an interrupted run never leaves a half-written image.
        """
        dest = Path(dest)
        if dest.exists():
            return False
        resp = self._get(url, auth=False) if isinstance(url, str) and url else None
        if resp is None or resp.status_code in EXPIRED_STATUS:
            resp = self._get(self.thumb_url(image_id, size), auth=False)
        resp.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(resp.content)
        tmp.replace(dest)
        if self.pause_s:
            time.sleep(self.pause_s)
        return True

def images_frame(records: list[dict], point: Point, crs_metric: str,
                 radius_m: float | None = None) -> pd.DataFrame:
    """Image records as a table with camera position, distance to `point` and attribution.

    Uses Mapillary's corrected position where available, otherwise the raw GPS position.
    Rows further away than `radius_m` are dropped (the API search area is a square).
    """
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    to_metric = Transformer.from_crs(4326, crs_metric, always_xy=True)

    def position(row):
        geom = row.get("computed_geometry")
        if not isinstance(geom, dict):
            geom = row.get("geometry")
        return geom["coordinates"] if isinstance(geom, dict) else (float("nan"), float("nan"))

    lon, lat = zip(*[position(r) for _, r in df.iterrows()])
    x, y = to_metric.transform(lon, lat)
    df["cam_x"], df["cam_y"] = x, y
    df["distance_m"] = ((df["cam_x"] - point.x) ** 2 + (df["cam_y"] - point.y) ** 2) ** 0.5
    creator = df["creator"] if "creator" in df else pd.Series([None] * len(df))
    df["username"] = creator.map(lambda c: c.get("username") if isinstance(c, dict) else None)
    df["image_url"] = "https://www.mapillary.com/app/?pKey=" + df["id"].astype(str)
    df["captured"] = pd.to_datetime(df["captured_at"], unit="ms")
    if radius_m is not None:
        df = df[df["distance_m"] <= radius_m]
    return df.reset_index(drop=True)

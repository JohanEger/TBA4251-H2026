"""Client for OGC API - Feature services, such as Riksantikvaren's SEFRAK API.

The standard defines:
    /collections                                lists available collections
    /collections/{collectionId}/items?bbox=...  returns geojson pages, linked with rel="next"
"""

from __future__ import annotations

import json
from os import path
from pathlib import Path

import requests

GEOJSON = "application/geo+json"

class OgcFeaturesClient:
    def __init__(self, base_url: str, session: requests.Session | None = None, timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout = timeout

    def _get(self, url: str, params: dict | None = None) -> dict:
        resp = self.session.get(url, params=params, timeout=self.timeout, headers={"Accept": f"{GEOJSON}, application/json"})
        resp.raise_for_status()
        return resp.json()

    def collections(self) -> list[dict]:
        """List all collections offered by the service."""
        return self._get(f"{self.base_url}/collections", {"f": "json"})["collections"]

    def find_collection(self, hint: str | None = None) -> str:
        """Collection id: `hint` if given, otherwise the only collection, otherwise
        the first whose id or title mentions 'bygning' or 'sefrak'."""
        cols = self.collections()
        ids = [c["id"] for c in cols]
        if hint:
            if hint not in ids:
                raise ValueError(f"Collection '{hint}' not found. Available: {ids}")
            return hint
        if len(cols) == 1:
            return ids[0]
        for c in cols:
            text = f"{c['id']} {c.get('title', '')}".lower()
            if "bygning" in text or "sefrak" in text:
                return c["id"]
        raise ValueError(f"Could not pick a collection automatically. Available: {ids}. "
                         "Set sefrak_api.collection in config.yaml.")

    def items(self, collection: str, bbox: list[float] | None = None,
              page_size: int = 1000, max_pages: int = 1000) -> list[dict]:
        """All features in the collection (within bbox), following rel="next" links."""
        url = f"{self.base_url}/collections/{collection}/items"
        params: dict | None = {"limit": page_size, "f": "json"}
        if bbox is not None:
            params["bbox"] = ",".join(str(v) for v in bbox)

        features: list[dict] = []
        for _ in range(max_pages):
            page = self._get(url, params)
            batch = page.get("features", [])
            features.extend(batch)
            next_link = next((link["href"] for link in page.get("links", [])
                              if link.get("rel") == "next"), None)
            if not next_link or not batch:
                return features
            url, params = next_link, None  # the next link already carries the query
        raise RuntimeError(f"Stopped after {max_pages} pages; increase max_pages.")

def save_geojson(features: list[dict], path: Path | str) -> Path:
    """Write features as a GeoJSON FeatureCollection, creating folders as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features},
                               ensure_ascii=False), encoding="utf-8")
    return path
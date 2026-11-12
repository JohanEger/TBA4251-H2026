"""Download SEFRAK buildings for the study area from Riksantikvaren's OGC API.

The API is queried with the bounding box of the AOI polygon (paths.aoi), and the
result is clipped to the polygon itself. Features are saved unmodified to
data/raw/sefrak.geojson.

Usage:
  python scripts/00_fetch_sefrak.py              # AOI from config
  python scripts/00_fetch_sefrak.py --list       # show available collections and exit
  python scripts/00_fetch_sefrak.py --collection <id>
"""
from __future__ import annotations

import argparse

from shapely.geometry import shape

from facade.aoi import aoi_bbox, load_aoi
from facade.config import load_config
from facade.data.ogc_api import OgcFeaturesClient, save_geojson

def main() -> None:
    cfg = load_config()
    api = cfg["sefrak_api"]

    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Download SEFRAK buildings in the AOI.")   
    parser.add_argument("--list", action="store_true", help="list collections and exit")
    parser.add_argument("--collection", default=api.get("collection"))
    args = parser.parse_args()

    # Create a client for the OGC API
    client = OgcFeaturesClient(api["base_url"])

    if args.list:
        print("Available collections:")
        for c in client.collections():
            print(f"  {c['id']}: {c.get('title', '')}")
        return

    aoi = load_aoi(cfg.path("aoi"))
    collection = client.find_collection(args.collection)
    print(f"Collection: {collection}")

    # Fetch features in the AOI bounding box, following rel="next" links
    features = client.items(collection, bbox=aoi_bbox(aoi), page_size=api["page_size"])
    print(f"{len(features)} features in AOI bounding box.")

    # Filter the raw GeoJSON features with shapely rather than facade.aoi.clip_to_aoi.
    # Raw data is saved exactly as the API returned it. 
    inside = [f for f in features
              if f.get("geometry") and shape(f["geometry"]).intersects(aoi)]
    out = save_geojson(inside, cfg.path("sefrak"))
    print(f"Saved {len(inside)} features inside AOI polygon to {out}.")
    if inside:
        print("Properties of first feature:", list(inside[0].get("properties", {})))


if __name__ == "__main__":
    main()
"""Check Mapillary coverage for all labelled SEFRAK buildings.

For each building, searches for images within `mapillary.search_radius_m` of its
point and records how many there are, of which camera types, and how close.
API responses are cached in data/interim/mapillary/, so the script can be
stopped and restarted without repeating requests.

Outputs:
  data/interim/image_coverage.csv     one row per building
  data/interim/candidate_images.csv   one row per image within the radius (input to #18)

Usage:
  python scripts/02_image_coverage.py [--limit N]
"""

from __future__ import annotations

import argparse

import geopandas as gpd
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point
from tqdm import tqdm

from facade.config import get_secret, load_config
from facade.imagery.mapillary import MapillaryClient, images_frame

DROP_COLUMNS = ["creator", "geometry", "computed_geometry", "sequence_dict"]

def summarise(df: pd.DataFrame) -> dict:
    """Coverage numbers for one building's images."""
    if df.empty:
        return {"n_images": 0, "n_perspective": 0, "n_fisheye": 0, "n_spherical": 0,
                "n_usable": 0, "nearest_m": None, "newest_year": None}
    types = df["camera_type"].value_counts()
    usable = df[df["camera_type"].isin(["perspective", "fisheye"])]   # D12
    return {
        "n_images": len(df),
        "n_perspective": int(types.get("perspective", 0)),
        "n_fisheye": int(types.get("fisheye", 0)),
        "n_spherical": int(types.get("spherical", 0) + types.get("equirectangular", 0)),
        "n_usable": len(usable),
        "nearest_m": round(float(usable["distance_m"].min()), 1) if len(usable) else None,
        "newest_year": int(usable["captured"].dt.year.max()) if len(usable) else None,
    }


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Check Mapillary coverage for labelled buildings.")
    parser.add_argument("--limit", type=int, help="only process the first N buildings")
    args = parser.parse_args()

    crs = cfg["crs_metric"]
    id_field = cfg["sefrak"]["building_id_field"]
    radius = cfg["mapillary"]["search_radius_m"]
    cov = cfg["coverage"]

    buildings = gpd.read_file(cfg.path("interim") / "sefrak_labelled.gpkg").to_crs(crs)
    if args.limit:
        buildings = buildings.head(args.limit)

    cx, cy = Transformer.from_crs(4326, crs, always_xy=True).transform(*cov["centre_lonlat"])
    centre = Point(cx, cy)

    client = MapillaryClient(get_secret("MAPILLARY_TOKEN"),
                             cache_dir=cfg.path("interim") / "mapillary",
                             crs_metric=crs, pause_s=cfg["mapillary"].get("pause_s", 0.0))

    rows, candidates = [], []
    for _, b in tqdm(buildings.iterrows(), total=len(buildings)):
        point = b.geometry.centroid
        records = client.images_near(str(b[id_field]), point, radius)
        df = images_frame(records, point, crs, radius_m=radius)
        rows.append({
            id_field: b[id_field],
            "label": b["label"],
            "central": point.distance(centre) <= cov["centre_radius_m"],
            **summarise(df),
        })
        if len(df):
            candidates.append(df.drop(columns=[c for c in DROP_COLUMNS if c in df])
                              .assign(**{id_field: b[id_field]}))

    coverage = pd.DataFrame(rows)
    coverage["newest_year"] = coverage["newest_year"].astype("Int64")
    out_dir = cfg.path("interim")
    coverage.to_csv(out_dir / "image_coverage.csv", index=False)
    if candidates:
        pd.concat(candidates, ignore_index=True).to_csv(out_dir / "candidate_images.csv", index=False)

    coverage["covered"] = coverage["n_usable"] > 0
    print("\nShare of buildings with at least one usable image (perspective or fisheye):")
    print(coverage.groupby("label")["covered"].agg(buildings="size", covered="sum", share="mean")
          .round(2).to_string())
    print("\nCentral vs outer Trondheim:")
    print(coverage.groupby("central")["covered"].agg(buildings="size", covered="sum", share="mean")
          .round(2).to_string())
    print(f"\nSaved {out_dir / 'image_coverage.csv'} and {out_dir / 'candidate_images.csv'}")


if __name__ == "__main__":
    main()
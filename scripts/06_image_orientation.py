"""Fetch the EXIF orientation of every downloaded image (needed before M3).

Some images were taken with the camera upside down, and Mapillary's thumbnails are not
rotated. This script fetches the orientation from the Graph API once and stores it in
`data/interim/image_orientation.csv`. Images are turned upright when loaded, with
`facade.imagery.orientation.open_upright`. The files on disk are not changed.
"""

from __future__ import annotations

import pandas as pd

from facade.config import get_secret, load_config
from facade.imagery.mapillary import MapillaryClient
from facade.imagery.orientation import fetch_orientations


def main() -> None:
    cfg = load_config()
    interim = cfg.path("interim")
    client = MapillaryClient(get_secret("MAPILLARY_TOKEN"), interim / "mapillary", cfg["crs_metric"],
                             pause_s=cfg["mapillary"]["pause_s"])

    downloaded = pd.read_csv(interim / "downloaded_images.csv", dtype={"image_id": str})
    orient = fetch_orientations(client, downloaded["image_id"], interim / "image_orientation.csv")

    print(f"Orientation known for {len(orient)} of {downloaded['image_id'].nunique()} downloaded images")
    print(orient["exif_orientation"].value_counts().sort_index().to_string())

    kept_file = interim / "filtered_images.csv"
    if kept_file.exists():
        kept = pd.read_csv(kept_file, dtype={"image_id": str}).merge(orient, on="image_id", how="left")
        turned = kept[kept["exif_orientation"].fillna(1) != 1]
        print(f"\nKept images with EXIF orientation other than 1: {len(turned)} of {len(kept)}. "
              "These are the candidates to check by hand, since most thumbnails are already upright.")


if __name__ == "__main__":
    main()
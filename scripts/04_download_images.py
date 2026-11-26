"""Download the selected images and save attribution (issue #19).

Goes through `data/interim/ranked_images.csv` building by building in rank order,
downloads thumbnails to `data/raw/images/<image_id>.jpg`, skips faulty images
(black or flat frames) and falls back to the next-ranked image, until each building
has `max_images_per_building` usable images or runs out. A second run downloads
nothing new. Writes

    data/interim/downloaded_images.csv  usable images, input to #20
    data/interim/download_log.csv       every image tried, with status and grey values
    data/interim/image_attribution.csv  every image on disk, photographer, link, licence
"""

from __future__ import annotations

import pandas as pd

from facade.config import get_secret, load_config
from facade.imagery.download import attribution_manifest, download_ranked
from facade.imagery.mapillary import MapillaryClient

def main() -> None:
    cfg = load_config()
    interim = cfg.path("interim")
    dl = cfg["download"]
    building = "bygningsnummer"

    ranked = pd.read_csv(interim / "ranked_images.csv", dtype={"image_id": str, "sequence": str})
    client = MapillaryClient(get_secret("MAPILLARY_TOKEN"), interim / "mapillary",
                             cfg["crs_metric"], pause_s=cfg["mapillary"]["pause_s"])

    log = download_ranked(
        ranked, client, cfg.path("images"), building,
        max_per_building=cfg["mapillary"]["max_images_per_building"],
        size=dl["thumb_size"], min_brightness=dl["min_brightness"],
        min_contrast=dl["min_contrast"], progress_every=250)

    log.to_csv(interim / "download_log.csv", index=False)
    ok = log[log["status"] == "ok"].drop(columns=["downloaded", "error", "status"])
    ok.to_csv(interim / "downloaded_images.csv", index=False)
    attribution_manifest(log).to_csv(interim / "image_attribution.csv", index=False)

    print(f"\nTried {len(log)} images, downloaded {int(log['downloaded'].sum())} in this run")
    print(log["status"].value_counts().to_string())
    per_building = ok.groupby(building).size()
    print(f"\nBuildings with >= 1 usable image: {len(per_building)}")
    print(f"Images per building: {per_building.value_counts().sort_index().to_dict()}")
    print(ok.groupby("label").agg(buildings=(building, "nunique"), images=("image_id", "size")).to_string())


if __name__ == "__main__":
    main()
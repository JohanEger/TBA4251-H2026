"""Select the images that face each building (issue #18).

Reads the candidates from #17 (no new API calls) and the labelled SEFRAK buildings,
applies the selection in `facade.imagery.selection` with thresholds from config.yaml,
and writes

    data/interim/selected_images.csv     one row per selected image
    data/interim/ranked_images.csv       all images that passed the filters, ranked,
                                         for fallback when an image is unusable (#19)
    data/interim/selection_attrition.csv images and buildings left after each step
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from facade.config import load_config
from facade.imagery.selection import prepare_candidates, select_images

OUTPUT_COLUMNS = [
    "image_id", "bygningsnummer", "label", "rank", "distance_m", "angle_deg",
    "heading_deg", "bearing_deg", "camera_type", "captured", "username",
    "image_url", "sequence", "thumb_1024_url",
]

def main() -> None:
    cfg = load_config()
    interim = cfg.path("interim")
    bid = cfg["sefrak"]["building_id_field"]
    sel = cfg["selection"]

    buildings = gpd.read_file(interim / "sefrak_labelled.gpkg")
    candidates = pd.read_csv(interim / "candidate_images.csv",
                             dtype={"id": str, "sequence": str, bid: str})
    candidates = prepare_candidates(candidates, buildings, bid, cfg["crs_metric"])

    selected, attrition, ranked = select_images(
        candidates, bid,
        camera_types=sel["camera_types"],
        min_distance_m=sel["min_distance_m"],
        max_distance_m=sel["max_distance_m"],
        max_angle_deg=sel["max_angle_deg"],
        angle_bin_deg=sel["angle_bin_deg"],
        max_images_per_building=cfg["mapillary"]["max_images_per_building"],
        return_ranked=True,
    )

    names = {"id": "image_id", bid: "bygningsnummer"}
    selected = selected.rename(columns=names)
    selected[OUTPUT_COLUMNS].to_csv(interim / "selected_images.csv", index=False)
    ranked.rename(columns=names)[OUTPUT_COLUMNS].to_csv(interim / "ranked_images.csv", index=False)
    attrition.to_csv(interim / "selection_attrition.csv", index=False)

    per_building = selected.groupby("bygningsnummer").size()
    print(attrition.to_string(index=False))
    print(f"\nRanked images kept for fallback: {len(ranked)}")
    print(f"\nBuildings with >= 1 selected image: {len(per_building)} of {len(buildings)} labelled")
    print(f"Images per building: {per_building.value_counts().sort_index().to_dict()}")
    print(selected.drop_duplicates("bygningsnummer")["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
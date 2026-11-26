"""Select the images that face each building (#18, #26).

Reads the candidates from #17 (no new API calls) and the labelled SEFRAK buildings,
applies the selection method set in config.yaml (`selection.method`), and writes

    data/interim/selected_images.csv     one row per selected image
    data/interim/ranked_images.csv       all images that passed the filters, ranked,
                                         for fallback when an image is unusable (#19)
    data/interim/selection_attrition.csv images and buildings left after each step
    data/interim/no_footprint.csv        labelled buildings without an FKB footprint
                                         (footprint method only)
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from facade.config import load_config
from facade.data.footprints import load_footprints, split_by_footprint
from facade.imagery.selection import (add_facade_geometry, prepare_candidates, select_images,
                                      settings_from_config)

OUTPUT_COLUMNS = [
    "image_id", "bygningsnummer", "label", "rank", "distance_m", "angle_deg",
    "heading_deg", "bearing_deg", "camera_type", "captured", "username",
    "image_url", "sequence", "thumb_1024_url",
]


def main() -> None:
    cfg = load_config()
    interim = cfg.path("interim")
    crs = cfg["crs_metric"]
    bid = cfg["sefrak"]["building_id_field"]
    method = cfg["selection"]["method"]
    settings = settings_from_config(cfg)

    buildings = gpd.read_file(interim / "sefrak_labelled.gpkg")
    candidates = pd.read_csv(interim / "candidate_images.csv",
                             dtype={"id": str, "sequence": str, bid: str})
    n_all = len(candidates), candidates[bid].nunique()

    if method == "footprint":
        fp_cfg = cfg["footprints"]
        footprints = load_footprints(cfg.path("fkb_bygning"), fp_cfg["layer"], fp_cfg["id_field"], crs)
        footprints = footprints.rename(columns={fp_cfg["id_field"]: bid})
        matched, unmatched = split_by_footprint(buildings, footprints, bid)
        unmatched[[bid, "label"]].to_csv(interim / "no_footprint.csv", index=False)
        labels = pd.DataFrame({bid: matched[bid].astype(str), "label": matched["label"]})
        candidates = candidates.merge(labels, on=bid, how="inner", validate="many_to_one")
        geo = cfg["selection"]["footprint"]
        candidates = add_facade_geometry(
            candidates, footprints, bid, crs, max_range_m=settings["max_distance_m"],
            fan_half_width_deg=geo["fan_half_width_deg"], fan_step_deg=geo["fan_step_deg"],
            inside_tolerance_m=geo["inside_tolerance_m"], min_wall_length_m=geo["min_wall_length_m"])
        print(f"{len(footprints)} footprints, {len(matched)} of {len(buildings)} labelled buildings matched")
        print("Line of sight:", candidates["hit_status"].value_counts().to_dict())
        print(f"Cameras moved out of a footprint: {int(candidates['snapped'].sum())}")
        hit_column = "hit_status"
    elif method == "point":
        candidates = prepare_candidates(candidates, buildings, bid, crs)
        hit_column = None
    else:
        raise ValueError(f"Unknown selection method: {method}")

    selected, attrition, ranked = select_images(
        candidates, bid, **settings, return_ranked=True, hit_column=hit_column)
    if method == "footprint":
        attrition.loc[0, "step"] = "has footprint"
        attrition = pd.concat([pd.DataFrame([{"step": "candidates", "images": n_all[0],
                                              "buildings": n_all[1]}]), attrition], ignore_index=True)

    names = {"id": "image_id", bid: "bygningsnummer"}
    selected = selected.rename(columns=names)
    selected[OUTPUT_COLUMNS].to_csv(interim / "selected_images.csv", index=False)
    ranked.rename(columns=names)[OUTPUT_COLUMNS].to_csv(interim / "ranked_images.csv", index=False)
    attrition.to_csv(interim / "selection_attrition.csv", index=False)

    per_building = selected.groupby("bygningsnummer").size()
    print(f"\nMethod: {method}")
    print(attrition.to_string(index=False))
    print(f"\nRanked images kept for fallback: {len(ranked)}")
    print(f"Buildings with >= 1 selected image: {len(per_building)} of {len(buildings)} labelled")
    print(f"Images per building: {per_building.value_counts().sort_index().to_dict()}")
    print(selected.drop_duplicates("bygningsnummer")["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
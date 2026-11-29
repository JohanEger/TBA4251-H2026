"""Build the image dataset with labels and cross-validation folds.

Joins the kept images with the labelled SEFRAK buildings, adds the binary label (D18),
the upside-down flag and building coordinates, and assigns spatial and random folds
(D19). Warns if a fold has too few non-timber buildings.

Inputs:
  data/interim/filtered_images.csv    kept images, from script 05
  data/interim/sefrak_labelled.gpkg   labelled buildings, from script 01
  annotations/upside_down.csv         images found upside down by hand

Outputs:
  data/processed/dataset.csv          one row per image with label, folds and coordinates
  outputs/folds.csv                   buildings per class and fold, for each split

Usage:
  python scripts/07_build_dataset.py
"""

from __future__ import annotations

import geopandas as gpd
import pandas as pd

from facade.config import load_config
from facade.data.dataset import build_dataset
from facade.evaluate.splits import FOLD_COLUMNS, add_folds, check_folds, fold_summary
from facade.imagery.orientation import load_upside_down


def main():
    cfg = load_config()
    building = cfg["sefrak"]["building_id_field"]
    s = cfg["split"]
    interim = cfg.path("interim")

    images = pd.read_csv(interim / "filtered_images.csv", dtype={"image_id": str, building: str})
    buildings = gpd.read_file(interim / "sefrak_labelled.gpkg")
    ds = build_dataset(images, buildings, load_upside_down(cfg.path("upside_down")),
                       cfg["crs_metric"], building)
    ds = add_folds(ds, building, s["n_folds"], s["cell_size"], s["seed"])
    for w in check_folds(ds, building, s["min_non_timber"]):
        print("Warning:", w)

    processed = cfg.path("processed")
    processed.mkdir(parents=True, exist_ok=True)
    ds.to_csv(processed / "dataset.csv", index=False)

    summary = pd.concat({c: fold_summary(ds, building, c) for c in FOLD_COLUMNS}, names=["split", "fold"])
    outputs = cfg.path("outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    summary.to_csv(outputs / "folds.csv")

    print(f"{len(ds)} images, {ds[building].nunique()} buildings, {ds['cell'].nunique()} cells, "
          f"{ds['upside_down'].sum()} upside down")
    print(summary.to_string())


if __name__ == "__main__":
    main()

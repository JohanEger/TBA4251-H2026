"""Extract image embeddings with frozen ImageNet CNNs for every image in the dataset.

Runs every backbone and crop size in `embeddings.runs` (D20, D22). Embeddings are cached,
so a second run computes only images that are new or whose settings changed. Pretrained
weights are downloaded by torchvision on first use.

Inputs:
  data/processed/dataset.csv              images and upside-down flags, from script 07
  data/raw/images/<image_id>.jpg          downloaded images, from script 04

Outputs:
  data/processed/embeddings_<run>.npz     features per image, e.g. embeddings_efficientnet_b0_224.npz

Usage:
  python scripts/08_extract_embeddings.py
"""

from __future__ import annotations

import time

import pandas as pd

from facade.config import load_config
from facade.imagery.orientation import dataset_image_path, load_dataset_image
from facade.model.embeddings import (
    build_backbone,
    embedding_meta,
    make_transform,
    preprocessing,
    run_name,
    torch_embedder,
    update_embeddings,
)


def main():
    cfg = load_config()
    e = cfg["embeddings"]
    ds = pd.read_csv(cfg.path("processed") / "dataset.csv", dtype={"image_id": str})

    missing = [p for p in (dataset_image_path(cfg, i) for i in ds["image_id"]) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    upside_down = dict(zip(ds["image_id"], ds["upside_down"].astype(bool)))
    load_image = lambda i: load_dataset_image(cfg, i, upside_down[i])  # noqa: E731

    for run in e["runs"]:
        name = run_name(run)
        prep = preprocessing(run["arch"], e["weights"], run["crop"])
        start = time.perf_counter()
        embed = torch_embedder(build_backbone(run["arch"], e["weights"]), make_transform(**prep))
        out = update_embeddings(cfg.path("processed") / f"embeddings_{name}.npz", ds["image_id"],
                                load_image, embed, embedding_meta(run["arch"], e["weights"], prep),
                                batch_size=e["batch_size"], flip=e["flip"])
        print(f"{name}: {out['features'].shape[0]} images, {out['features'].shape[1]} features, "
              f"{out['computed']} computed in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()

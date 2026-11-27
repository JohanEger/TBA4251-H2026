"""Extract image embeddings with frozen ImageNet CNNs for every image in the dataset."""

import time

import pandas as pd

from facade.config import load_config
from facade.imagery.orientation import open_upright
from facade.model.embeddings import (build_backbone, embedding_meta, make_transform,
                                     preprocessing, run_name, torch_embedder, update_embeddings)


def main():
    cfg = load_config()
    e = cfg["embeddings"]
    ds = pd.read_csv(cfg.path("processed") / "dataset.csv", dtype={"image_id": str})

    images = cfg.path("images")
    files = {i: images / e["image_file"].format(image_id=i) for i in ds["image_id"]}
    missing = [p for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    upside_down = dict(zip(ds["image_id"], ds["upside_down"].astype(bool)))

    def load_image(i):
        return open_upright(files[i], 3 if upside_down[i] else 1)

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
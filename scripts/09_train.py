"""Train classifiers on the embeddings with cross-validation over spatial and random folds."""

import time

import pandas as pd
from sklearn.metrics import f1_score

from facade.config import load_config
from facade.model.embeddings import load_embeddings
from facade.model.train import cross_validate, image_features, prediction_tables

def main():
    cfg = load_config()
    t = cfg["train"]
    B = cfg["sefrak"]["building_id_field"]
    processed = cfg.path("processed")

    ds = pd.read_csv(processed / "dataset.csv", dtype={"image_id": str, B: str})
    emb = load_embeddings(processed / f"embeddings_{t['embedding']}.npz", ds["image_id"])
    X = image_features(emb, t["flip_mean"])
    groups = ds[B].to_numpy()

    for task, target in t["tasks"].items():
        y = ds[target].to_numpy()
        for split, fold_col in t["splits"].items():
            start = time.perf_counter()
            proba, classes, chosen = cross_validate(X, y, groups, ds[fold_col].to_numpy(),
                                                    t["C"], t["max_iter"])
            images, buildings = prediction_tables(ds, B, target, fold_col, proba, classes, chosen)
            images.to_csv(processed / f"predictions_{task}_{split}_images.csv", index=False)
            buildings.to_csv(processed / f"predictions_{task}_{split}_buildings.csv", index=False)
            f1_b = f1_score(buildings["true"], buildings["pred"], average="macro")
            f1_i = f1_score(images["true"], images["pred"], average="macro")
            print(f"{task:12s} {split:8s} macro F1 {f1_b:.3f} buildings, {f1_i:.3f} images, "
                  f"C per fold {list(chosen.values())}, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
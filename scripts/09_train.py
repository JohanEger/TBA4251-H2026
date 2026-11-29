"""Train classifiers on the embeddings of every run with cross-validation over spatial and random folds.

Fits logistic regression with nested cross-validation (D21) for every embedding run,
task and split in config.yaml, and saves the out-of-fold predictions.

Inputs:
  data/processed/dataset.csv              labels, building IDs and folds, from script 07
  data/processed/embeddings_<run>.npz     features per image, from script 08

Outputs:
  data/processed/predictions_<run>_<task>_<split>_images.csv     out-of-fold predictions per image
  data/processed/predictions_<run>_<task>_<split>_buildings.csv  mean probability per building
  outputs/model_comparison.csv            macro F1, chosen C and run time per run, task and split

Usage:
  python scripts/09_train.py
"""

from __future__ import annotations

import time

import pandas as pd
from sklearn.metrics import f1_score

from facade.config import load_config
from facade.model.embeddings import load_embeddings, run_name
from facade.model.train import cross_validate, image_features, prediction_path, prediction_tables


def main():
    cfg = load_config()
    t, e = cfg["train"], cfg["embeddings"]
    building = cfg["sefrak"]["building_id_field"]
    processed = cfg.path("processed")

    ds = pd.read_csv(processed / "dataset.csv", dtype={"image_id": str, building: str})
    groups = ds[building].to_numpy()
    rows = []
    for run in e["runs"]:
        name = run_name(run)
        emb = load_embeddings(processed / f"embeddings_{name}.npz", ds["image_id"])
        X = image_features(emb, t["flip_mean"])
        for task, target in t["tasks"].items():
            y = ds[target].to_numpy()
            for split, fold_col in t["splits"].items():
                start = time.perf_counter()
                proba, classes, chosen = cross_validate(X, y, groups, ds[fold_col].to_numpy(),
                                                        t["C"], t["max_iter"])
                images, buildings = prediction_tables(ds, building, target, fold_col, proba, classes, chosen)
                images.to_csv(prediction_path(processed, name, task, split, "images"), index=False)
                buildings.to_csv(prediction_path(processed, name, task, split, "buildings"), index=False)
                rows.append({"run": name, "arch": run["arch"], "crop": run["crop"],
                             "main": name == e["main"], "task": task, "split": split,
                             "features": X.shape[1],
                             "macro_f1_buildings": f1_score(buildings["true"], buildings["pred"], average="macro"),
                             "macro_f1_images": f1_score(images["true"], images["pred"], average="macro"),
                             "C": " ".join(str(c) for c in chosen.values()),
                             "seconds": round(time.perf_counter() - start)})
                r = rows[-1]
                print(f"{name:24s} {task:12s} {split:8s} macro F1 {r['macro_f1_buildings']:.3f} "
                      f"buildings, C {r['C']}, {r['seconds']} s")
    summary = pd.DataFrame(rows)
    outputs = cfg.path("outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    summary.to_csv(outputs / "model_comparison.csv", index=False)

    table = summary.pivot_table(index="run", columns=["task", "split"], values="macro_f1_buildings")
    for task in t["tasks"]:
        table[(task, "gap")] = table[(task, "random")] - table[(task, "spatial")]
    print(table.sort_index(axis=1).round(3).to_string())

if __name__ == "__main__":
    main()

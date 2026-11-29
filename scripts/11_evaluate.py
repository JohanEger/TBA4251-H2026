"""Evaluate all out-of-fold predictions with bootstrap intervals, and the planned comparisons.

Computes macro F1, balanced accuracy and accuracy with bootstrap intervals over buildings
and grid cells (D24) for every run, task and split that has predictions, plus a majority
baseline. Paired differences compare random against spatial folds and the run pairs in
`evaluate.comparisons`. Prints the main results.

Inputs:
  data/processed/predictions_<run>_<task>_<split>_<level>.csv   from scripts 09 and 10

Outputs:
  outputs/metrics.csv                     metrics with intervals per run, task, split, level and unit
  outputs/differences.csv                 paired differences with intervals

Usage:
  python scripts/11_evaluate.py
"""

from __future__ import annotations

import itertools

import pandas as pd

from facade.config import load_config
from facade.evaluate.metrics import evaluate, majority_predictions, paired_difference
from facade.model.embeddings import finetune_run_name, run_name
from facade.model.train import prediction_path


def main():
    cfg = load_config()
    ev, t, e, ft = cfg["evaluate"], cfg["train"], cfg["embeddings"], cfg["finetune"]
    building = cfg["sefrak"]["building_id_field"]
    processed, outputs = cfg.path("processed"), cfg.path("outputs")
    kw = dict(n_boot=ev["n_boot"], seed=ev["seed"], ci=ev["ci"])
    runs = [run_name(r) for r in e["runs"]] + [finetune_run_name(ft["arch"], ft["crop"])]

    def load(run, task, split, level):
        path = prediction_path(processed, run, task, split, level)
        return pd.read_csv(path, dtype={building: str, "image_id": str}) if path.exists() else None

    rows, preds = [], {}
    for run, task, split in itertools.product(runs, t["tasks"], t["splits"]):
        b = load(run, task, split, "buildings")
        if b is None:
            continue
        i = load(run, task, split, "images")
        preds[(run, task, split)] = b
        classes = sorted(b["true"].unique())
        base = {"run": run, "main": run == e["main"], "task": task, "split": split}
        rows.append({**base, "level": "buildings", "unit": "building",
                     **evaluate(b["true"], b["pred"], classes, b[building], **kw)})
        rows.append({**base, "level": "buildings", "unit": "cell",
                     **evaluate(b["true"], b["pred"], classes, b["cell"], **kw)})
        rows.append({**base, "level": "images", "unit": "building",
                     **evaluate(i["true"], i["pred"], classes, i[building], **kw)})

    for task in t["tasks"]:
        b = next(v for k, v in preds.items() if k[1] == task)
        rows.append({"run": "majority", "main": False, "task": task, "split": "any",
                     "level": "buildings", "unit": "building",
                     **evaluate(b["true"], majority_predictions(b["true"]),
                                sorted(b["true"].unique()), b[building], **kw)})

    diffs = []

    def compare(name, ka, kb):
        a, b = preds.get(ka), preds.get(kb)
        if a is None or b is None:
            return
        classes = sorted(a["true"].unique())
        for unit, col in (("building", building), ("cell", "cell")):
            diffs.append({"comparison": name, "a": "/".join(ka), "b": "/".join(kb), "task": ka[1],
                          "unit": unit, **paired_difference(a, b, building, classes, col, **kw)})

    for run, task in itertools.product(runs, t["tasks"]):
        compare("random - spatial", (run, task, "random"), (run, task, "spatial"))
    for (ra, rb), task, split in itertools.product(ev["comparisons"], t["tasks"], t["splits"]):
        compare(f"{ra} - {rb}", (ra, task, split), (rb, task, split))

    metrics, differences = pd.DataFrame(rows), pd.DataFrame(diffs)
    outputs.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(outputs / "metrics.csv", index=False)
    differences.to_csv(outputs / "differences.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["run", "task", "split", "level", "macro_f1", "macro_f1_low", "macro_f1_high",
            "balanced_accuracy", "balanced_accuracy_low", "balanced_accuracy_high"]
    shown = metrics["run"].isin([e["main"], "majority"]) & metrics["unit"].eq("building")
    print(metrics.loc[shown, cols].round(3).to_string(index=False))
    shown = differences["a"].str.startswith(e["main"] + "/") | differences["comparison"].ne("random - spatial")
    print(differences.loc[shown, ["comparison", "a", "unit", "difference", "low", "high",
                                  "share_above_zero"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()

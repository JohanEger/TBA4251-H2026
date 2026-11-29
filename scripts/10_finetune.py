"""Fine-tune the last blocks of a pretrained CNN with cross-validation over the same folds.

Trains the backbone in `finetune:` in config.yaml (D23) on the same folds as script 09,
and saves the out-of-fold predictions in the same format, so script 11 evaluates them
like the other runs. Pretrained weights are downloaded by torchvision on first use.

Inputs:
  data/processed/dataset.csv              labels, building IDs and folds, from script 07
  data/raw/images/<image_id>.jpg          downloaded images, from script 04

Outputs:
  data/processed/predictions_ft_<arch>_<crop>_<task>_<split>_images.csv     per image
  data/processed/predictions_ft_<arch>_<crop>_<task>_<split>_buildings.csv  per building
  outputs/finetune_log_ft_<arch>_<crop>.csv   training loss and time per split, fold and epoch

Usage:
  python scripts/10_finetune.py                    # all splits in finetune.splits
  python scripts/10_finetune.py --splits spatial   # only these splits
  python scripts/10_finetune.py --folds 0          # only these test folds, to time a run; nothing is saved
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
from sklearn.metrics import f1_score

from facade.config import load_config
from facade.imagery.orientation import load_dataset_image
from facade.model.embeddings import finetune_run_name, preprocessing
from facade.model.finetune import build_finetune_model, cross_validate_finetune, make_transforms, preload
from facade.model.train import prediction_path, prediction_tables


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained CNN with cross-validation over the folds.")
    parser.add_argument("--splits", nargs="*", help="split names, default from config")
    parser.add_argument("--folds", nargs="*", type=int, help="only these test folds, nothing is saved")
    args = parser.parse_args()

    cfg = load_config()
    ft = cfg["finetune"]
    building = cfg["sefrak"]["building_id_field"]
    processed, outputs = cfg.path("processed"), cfg.path("outputs")
    ds = pd.read_csv(processed / "dataset.csv", dtype={"image_id": str, building: str})

    upside_down = dict(zip(ds["image_id"], ds["upside_down"].astype(bool)))
    def load_image(i):
        return load_dataset_image(cfg, i, upside_down[i])

    prep = preprocessing(ft["arch"], ft["weights"], ft["crop"])
    start = time.perf_counter()
    images = preload(ds["image_id"], load_image, prep["resize"], prep["interpolation"])
    print(f"Loaded {len(images)} images in {time.perf_counter() - start:.0f} s")
    pair = make_transforms(prep["resize"], prep["crop"], prep["mean"], prep["std"],
                           prep["interpolation"], ft["scale"], ft["jitter"])

    run = finetune_run_name(ft["arch"], ft["crop"])
    task, target = ft["task"], cfg["train"]["tasks"][ft["task"]]
    y, groups = ds[target].to_numpy(), ds[building].to_numpy()

    def build(n):
        return build_finetune_model(ft["arch"], ft["weights"], ft["trainable_blocks"], n)

    histories = []
    for split in args.splits or ft["splits"]:
        fold_col = cfg["train"]["splits"][split]
        start = time.perf_counter()
        proba, classes, history = cross_validate_finetune(images, ds["image_id"], y, groups,
                                                          ds[fold_col], ft, build, pair,
                                                          only_folds=args.folds)
        histories += [{"split": split, **h} for h in history]
        done = ds[fold_col].isin(args.folds).to_numpy() if args.folds is not None else slice(None)
        no_c = {f: float("nan") for f in ds[fold_col].unique()}
        img, bld = prediction_tables(ds.loc[done], building, target, fold_col, proba[done], classes, no_c)
        print(f"{run} {task} {split}: macro F1 "
              f"{f1_score(bld['true'], bld['pred'], average='macro'):.3f} buildings, "
              f"{f1_score(img['true'], img['pred'], average='macro'):.3f} images, "
              f"{time.perf_counter() - start:.0f} s")
        if args.folds is None:
            img.to_csv(prediction_path(processed, run, task, split, "images"), index=False)
            bld.to_csv(prediction_path(processed, run, task, split, "buildings"), index=False)

    if args.folds is None:
        outputs.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(histories).to_csv(outputs / f"finetune_log_{run}.csv", index=False)


if __name__ == "__main__":
    main()

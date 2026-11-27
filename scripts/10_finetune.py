"""Fine-tune the last blocks of a pretrained CNN with cross-validation over the same folds.

Use --folds 0 to time a single fold. Nothing is saved then.
"""

import argparse
import time

import pandas as pd
from sklearn.metrics import f1_score

from facade.config import load_config
from facade.imagery.orientation import open_upright
from facade.model.embeddings import preprocessing
from facade.model.finetune import build_finetune_model, cross_validate_finetune, make_transforms, preload
from facade.model.train import prediction_tables

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="*", help="split names, default from config")
    parser.add_argument("--folds", nargs="*", type=int, help="only these test folds, nothing is saved")
    args = parser.parse_args()

    cfg = load_config()
    ft = cfg["finetune"]
    B = cfg["sefrak"]["building_id_field"]
    processed, outputs = cfg.path("processed"), cfg.path("outputs")
    ds = pd.read_csv(processed / "dataset.csv", dtype={"image_id": str, B: str})

    images_dir = cfg.path("images")
    image_file = cfg["embeddings"]["image_file"]
    upside_down = dict(zip(ds["image_id"], ds["upside_down"].astype(bool)))

    def load_image(i):
        return open_upright(images_dir / image_file.format(image_id=i), 3 if upside_down[i] else 1)

    prep = preprocessing(ft["arch"], ft["weights"], ft["crop"])
    start = time.perf_counter()
    images = preload(ds["image_id"], load_image, prep["resize"], prep["interpolation"])
    print(f"Loaded {len(images)} images in {time.perf_counter() - start:.0f} s")
    pair = make_transforms(prep["resize"], prep["crop"], prep["mean"], prep["std"],
                           prep["interpolation"], ft["scale"], ft["jitter"])

    run = f"ft_{ft['arch']}_{ft['crop']}"
    task, target = ft["task"], cfg["train"]["tasks"][ft["task"]]
    y, groups = ds[target].to_numpy(), ds[B].to_numpy()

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
        img, bld = prediction_tables(ds.loc[done], B, target, fold_col, proba[done], classes, no_c)
        print(f"{run} {task} {split}: macro F1 "
              f"{f1_score(bld['true'], bld['pred'], average='macro'):.3f} buildings, "
              f"{f1_score(img['true'], img['pred'], average='macro'):.3f} images, "
              f"{time.perf_counter() - start:.0f} s")
        if args.folds is None:
            stem = f"predictions_{run}_{task}_{split}"
            img.to_csv(processed / f"{stem}_images.csv", index=False)
            bld.to_csv(processed / f"{stem}_buildings.csv", index=False)

    if args.folds is None:
        outputs.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(histories).to_csv(outputs / f"finetune_log_{run}.csv", index=False)


if __name__ == "__main__":
    main()
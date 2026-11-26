"""Remove images that do not show a building facade (#28).

The decision comes from the manual review in `annotations/image_review.csv`
(notebook 07). As in Sun et al. (2025) section S2, every image is also classified with
a Places365 scene classifier and kept automatically if the summed probability of the
building-related categories in config.yaml reaches the threshold. This automatic
decision is used for images not yet reviewed and is kept for comparison. Model weights
are downloaded once to `data/models/`, and class probabilities are cached. Writes

    data/interim/places365_probs.npz   class probabilities per image (cache)
    data/interim/scene_filter.csv      every image with building score, top categories,
                                       Places365 decision, manual decision and final decision
    data/interim/filtered_images.csv   kept images, input to M3
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from facade.config import load_config
from facade.imagery.review import load_review, one_building_per_image
from facade.imagery.scene import (Places365Classifier, category_indices, decide,
                                  read_categories, summarise)

def download(url: str, dest: Path) -> None:
    """Download `url` to `dest` once, via a temporary file."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(dest)

def cached_probs(ids: list[str], paths: list[Path], cache: Path, classifier_factory,
                 batch_size: int) -> np.ndarray:
    """Probabilities for `ids`, computing only those not already in `cache`."""
    known = {}
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        known = dict(zip(data["ids"].tolist(), data["probs"]))
    todo = [i for i, image_id in enumerate(ids) if image_id not in known]
    if todo:
        print(f"Classifying {len(todo)} images")
        probs = classifier_factory().predict([paths[i] for i in todo], batch_size=batch_size)
        known.update({ids[i]: p for i, p in zip(todo, probs)})
        np.savez_compressed(cache, ids=np.array(list(known)), probs=np.stack(list(known.values())))
    return np.stack([known[i] for i in ids])

def main() -> None:
    cfg = load_config()
    interim = cfg.path("interim")
    sf = cfg["scene_filter"]
    building = "bygningsnummer"

    images = pd.read_csv(interim / "downloaded_images.csv", dtype={"image_id": str})
    images, merged, dropped = one_building_per_image(images, building)
    if merged or dropped:
        print(f"Images selected for several buildings: {merged} kept for one building, "
              f"{dropped} dropped because the buildings have different labels")
    ids = images["image_id"].tolist()
    paths = [cfg.path("images") / f"{i}.jpg" for i in ids]

    weights = cfg.path("models") / Path(sf["weights_url"]).name
    download(sf["weights_url"], weights)
    categories = read_categories(cfg.path("places365_categories"))
    building_idx = category_indices(categories, sf["building_categories"])

    probs = cached_probs(ids, paths, interim / "places365_probs.npz",
                         lambda: Places365Classifier(weights, arch=sf["arch"]), sf["batch_size"])
    scores = summarise(probs, categories, building_idx)
    scores["kept_places365"] = decide(scores["building_score"], sf["threshold"])
    result = pd.concat([images.reset_index(drop=True), scores], axis=1)

    review = load_review(cfg.path("image_review"))[["image_id", "shows_facade"]]
    result = result.merge(review, on="image_id", how="left", validate="one_to_one")
    result["shows_facade"] = result["shows_facade"].astype("boolean")
    reviewed = result["shows_facade"].notna()
    result["kept"] = result["shows_facade"].fillna(result["kept_places365"]).astype(bool)
    print(f"Manual review covers {int(reviewed.sum())} of {len(result)} images"
          + ("" if reviewed.all() else ", the rest use the Places365 decision"))

    cols = ["image_id", building, "label", "building_score", "top1", "top1_p", "top2", "top2_p",
            "top3", "top3_p", "kept_places365", "shows_facade", "kept"]
    result[cols].to_csv(interim / "scene_filter.csv", index=False)
    kept = result[result["kept"]]
    kept.drop(columns=["kept", "kept_places365", "shows_facade"]).to_csv(
        interim / "filtered_images.csv", index=False)

    print(f"\nKept {len(kept)} of {len(result)} images "
          f"(Places365 alone would keep {int(result['kept_places365'].sum())})")
    summary = pd.DataFrame({
        "images": result.groupby("label").size(),
        "kept images": kept.groupby("label").size(),
        "buildings": result.groupby("label")[building].nunique(),
        "kept buildings": kept.groupby("label")[building].nunique(),
    }).fillna(0).astype(int)
    print(summary.to_string())
    print("\nMost common top category among removed images:")
    print(result.loc[~result["kept"], "top1"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
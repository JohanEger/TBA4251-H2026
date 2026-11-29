"""Image embeddings from a frozen pretrained CNN, cached so each image is embedded once."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image, ImageOps


def run_name(run: dict) -> str:
    """Name of an embedding run, e.g. efficientnet_b0_224."""
    return f"{run['arch']}_{run['crop']}"

def finetune_run_name(arch: str, crop: int) -> str:
    """Name of a fine-tuning run, e.g. ft_efficientnet_b0_224."""
    return f"ft_{arch}_{crop}"

def preprocessing(arch: str, weights: str = "IMAGENET1K_V1", crop: int | None = None) -> dict:
    """Preprocessing of the torchvision weights, optionally with another crop size.

    The resize keeps the weights' ratio of resize to crop (256 to 224 for most models).
    """
    from torchvision.models import get_model_weights

    t = get_model_weights(arch)[weights].transforms()
    base_crop, base_resize = t.crop_size[0], t.resize_size[0]
    crop = crop or base_crop
    return {"resize": round(crop * base_resize / base_crop), "crop": crop,
            "interpolation": t.interpolation.value, "mean": list(t.mean), "std": list(t.std)}

def embedding_meta(arch: str, weights: str, prep: dict) -> dict:
    """Settings that change the embeddings. A cache made with other settings is not reused."""
    return json.loads(json.dumps({"arch": arch, "weights": weights, **prep}, sort_keys=True))

def save_cache(path: Path, features: dict, features_flip: dict | None, meta: dict) -> None:
    """Write embeddings to an .npz file, via a temporary file so a crash cannot corrupt it."""
    path = Path(path)
    ids = list(features)
    arrays = {"image_id": np.array(ids, dtype=str),
              "features": np.stack([features[i] for i in ids]),
              "meta": np.array(json.dumps(meta, sort_keys=True))}
    if features_flip is not None:
        arrays["features_flip"] = np.stack([features_flip[i] for i in ids])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)

def load_cache(path: Path) -> dict | None:
    """Cached embeddings, or None if there is no cache."""
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path) as z:
        return {"image_id": z["image_id"].tolist(),
                "features": z["features"],
                "features_flip": z["features_flip"] if "features_flip" in z.files else None,
                "meta": json.loads(str(z["meta"]))}

def update_embeddings(path: Path, ids: Iterable, load_image: Callable[[str], Image.Image],
                      embed_batch: Callable[[list], np.ndarray], meta: dict,
                      batch_size: int = 16, flip: bool = False, save_every: int = 10,
                      log: Callable = print) -> dict:
    """Embed the images in `ids` that are not cached yet and return all of them in `ids` order.

    `embed_batch` maps a list of PIL images to an array (n, d). With `flip`, the mirrored
    image is embedded too. Progress is saved every `save_every` batches.
    """
    ids = [str(i) for i in ids]
    if not ids:
        raise ValueError("no image ids")
    meta = json.loads(json.dumps(meta, sort_keys=True))
    cache = load_cache(path)
    if cache is not None and (cache["meta"] != meta or (flip and cache["features_flip"] is None)):
        log("Cached embeddings were made with other settings, recomputing all")
        cache = None

    done, done_flip = {}, ({} if flip else None)
    if cache is not None:
        done = dict(zip(cache["image_id"], cache["features"]))
        if flip:
            done_flip = dict(zip(cache["image_id"], cache["features_flip"]))

    todo = [i for i in ids if i not in done]
    for n, start in enumerate(range(0, len(todo), batch_size), start=1):
        batch = todo[start:start + batch_size]
        images = [load_image(i) for i in batch]
        done.update(zip(batch, np.asarray(embed_batch(images), dtype=np.float32)))
        if flip:
            mirrored = [ImageOps.mirror(im) for im in images]
            done_flip.update(zip(batch, np.asarray(embed_batch(mirrored), dtype=np.float32)))
        if n % save_every == 0:
            save_cache(path, done, done_flip, meta)
    if todo:
        save_cache(path, done, done_flip, meta)

    return {"image_id": np.array(ids),
            "features": np.stack([done[i] for i in ids]),
            "features_flip": np.stack([done_flip[i] for i in ids]) if flip else None,
            "computed": len(todo)}

def load_embeddings(path: Path, ids: Iterable) -> dict:
    """Cached embeddings for `ids`, in that order. Raises if any image is missing."""
    cache = load_cache(path)
    if cache is None:
        raise FileNotFoundError(path)
    ids = [str(i) for i in ids]
    index = {i: k for k, i in enumerate(cache["image_id"])}
    missing = [i for i in ids if i not in index]
    if missing:
        raise KeyError(f"{len(missing)} images have no embedding, e.g. {missing[:3]}")
    rows = [index[i] for i in ids]
    flip = cache["features_flip"]
    return {"image_id": np.array(ids), "features": cache["features"][rows],
            "features_flip": flip[rows] if flip is not None else None, "meta": cache["meta"]}

def build_backbone(arch: str, weights: str | None = "IMAGENET1K_V1"):
    """torchvision CNN with the classification layer replaced by identity, in eval mode."""
    from torch import nn
    from torchvision.models import get_model

    model = get_model(arch, weights=weights)
    if hasattr(model, "fc"):
        model.fc = nn.Identity()
    elif hasattr(model, "classifier"):
        model.classifier = nn.Identity()
    else:
        raise ValueError(f"do not know how to remove the classifier of {arch}")
    return model.eval()

def make_transform(resize: int, crop: int, mean, std, interpolation: str = "bilinear"):
    """ImageNet preprocessing, shorter side resized, centre crop, tensor, normalised."""
    from torchvision import transforms
    mode = transforms.InterpolationMode[interpolation.upper()]
    return transforms.Compose([transforms.Resize(resize, interpolation=mode, antialias=True),
                               transforms.CenterCrop(crop), transforms.ToTensor(),
                               transforms.Normalize(mean, std)])

def torch_embedder(model, transform) -> Callable[[list], np.ndarray]:
    """Function that embeds a list of PIL images with `model` on the CPU."""
    import torch

    def embed(images: list) -> np.ndarray:
        x = torch.stack([transform(im) for im in images])
        with torch.inference_mode():
            return model(x).numpy()
    return embed

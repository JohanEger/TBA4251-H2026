"""Upside-down thumbnails.

Some images were taken with the camera upside down. The Graph API gives the EXIF
orientation of the original upload, but Mapillary has already turned most thumbnails
upright, so the field cannot be used directly (365 of 1,557 images have orientation 3,
while only a few thumbnails are upside down). It is used to pick candidates, which are
checked by hand, and images marked upside down are turned when loaded. The files on
disk are not changed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
from PIL import Image

# EXIF orientation -> transpose that makes the image upright (same mapping as PIL's exif_transpose)
TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def apply_orientation(img: Image.Image, orientation) -> Image.Image:
    """Image turned upright. Unknown or missing orientation leaves it unchanged."""
    try:
        code = int(orientation)
    except (TypeError, ValueError):
        return img
    return img.transpose(TRANSPOSE[code]) if code in TRANSPOSE else img


def open_upright(path: Path | str, orientation=1) -> Image.Image:
    """Open an image as RGB and turn it upright."""
    with Image.open(path) as img:
        return apply_orientation(img.convert("RGB"), orientation)


def fetch_orientations(client, image_ids, cache_path: Path | str, save_every: int = 100) -> pd.DataFrame:
    """EXIF orientation for each image, fetched from the Graph API once and cached.

    Images without the field get 1 (upright). Failed requests are not cached, so they
    are tried again on the next run.
    """
    cache_path = Path(cache_path)
    cache = (pd.read_csv(cache_path, dtype={"image_id": str}) if cache_path.exists()
             else pd.DataFrame(columns=["image_id", "exif_orientation"]))
    known = set(cache["image_id"])
    new, failed = [], 0
    todo = [str(i) for i in dict.fromkeys(image_ids) if str(i) not in known]
    for n, image_id in enumerate(todo, start=1):
        try:
            value = client.image_field(image_id, "exif_orientation")
            new.append({"image_id": image_id, "exif_orientation": int(value) if value else 1})
        except (requests.RequestException, KeyError, ValueError):
            failed += 1
        if new and (n % save_every == 0 or n == len(todo)):
            cache = pd.concat([cache, pd.DataFrame(new)], ignore_index=True)
            cache.to_csv(cache_path, index=False)
            new = []
    if failed:
        print(f"{failed} requests failed, run again to retry them")
    ids = [str(i) for i in image_ids]
    return cache[cache["image_id"].isin(ids)].reset_index(drop=True)

def load_upside_down(path: Path | str) -> set[str]:
    """IDs of images marked upside down in the manual check (empty if not done)."""
    path = Path(path)
    if not path.exists():
        return set()
    df = pd.read_csv(path, dtype={"image_id": str})
    return set(df.loc[df["upside_down"].astype(str).str.lower() == "true", "image_id"])

def dataset_image_path(cfg, image_id: str) -> Path:
    """Path of a downloaded dataset image, from `paths.images` and `embeddings.image_file`."""
    return cfg.path("images") / cfg["embeddings"]["image_file"].format(image_id=image_id)


def load_dataset_image(cfg, image_id: str, upside_down: bool = False) -> Image.Image:
    """A downloaded dataset image as upright RGB. `upside_down` marks images found upside
    down by hand, which are rotated 180°."""
    return open_upright(dataset_image_path(cfg, image_id), 3 if upside_down else 1)

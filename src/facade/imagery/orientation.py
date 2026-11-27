"""Image orientation from Mapillary (EXIF orientation of the original upload).

Some images were taken with the camera upside down, and Mapillary's thumbnails are not
rotated. The orientation is fetched once per image and stored, and images are turned
upright when loaded. The files on disk are left as downloaded, so loading is safe to
repeat.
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
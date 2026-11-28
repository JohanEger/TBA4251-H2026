"""Simple checks for faulty images (#19).

Some Mapillary images are completely black or a single flat colour. They are found
from the grey values of the downloaded image, since no API field reveals them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def grey_stats(path: Path | str) -> tuple[float, float]:
    """Mean and standard deviation of the grey values (0-255) of an image."""
    with Image.open(path) as img:
        grey = np.asarray(img.convert("L"), dtype=float)
    return float(grey.mean()), float(grey.std())


def is_faulty(mean: float, std: float, min_brightness: float, min_contrast: float) -> bool:
    """True for images that are too dark or too uniform to show a facade."""
    return mean < min_brightness or std < min_contrast

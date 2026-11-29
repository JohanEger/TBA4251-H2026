"""Manual review of whether each image shows a facade (D16).

Images are shown in pages of numbered thumbnails, grouped by building. The reviewer
types the numbers of the images that do NOT show the facade clearly enough to judge
its cladding. Results are appended to a CSV after every page, so the review can be
stopped and resumed. The label is not shown, so it cannot influence the judgement.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["image_id", "shows_facade", "reviewed_at"]

def parse_rejects(text: str, n: int) -> set[int] | str:
    """Numbers (1..n) of rejected images from input like '3 7, 12'.

    Returns 'quit' for q, 'undo' for u, all numbers for 'all', and an empty set for
    '0' or 'ok' (all images show a facade). Empty input raises ValueError, since
    pressing Escape in a notebook input box also gives an empty string.
    """
    text = text.strip().lower()
    if text in ("q", "quit"):
        return "quit"
    if text in ("u", "undo"):
        return "undo"
    if text == "all":
        return set(range(1, n + 1))
    if text in ("0", "ok"):
        return set()
    if not text:
        raise ValueError("Empty input. Type 0 or ok if all images show a facade")
    parts = [p for p in re.split(r"[\s,;]+", text) if p]
    if not all(p.isdigit() for p in parts):
        raise ValueError(f"Use numbers 1-{n}, 'all', 'u' or 'q': {text!r}")
    numbers = {int(p) for p in parts}
    bad = sorted(k for k in numbers if not 1 <= k <= n)
    if bad:
        raise ValueError(f"Numbers outside 1-{n}: {bad}")
    return numbers

def load_review(path: Path | str) -> pd.DataFrame:
    """Review so far, or an empty table. If an image was judged twice, the last judgement counts."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    review = pd.read_csv(path, dtype={"image_id": str})
    return review.drop_duplicates("image_id", keep="last").reset_index(drop=True)

def review_queue(images: pd.DataFrame, review: pd.DataFrame, building: str) -> pd.DataFrame:
    """Images not yet reviewed, grouped by building and in rank order."""
    todo = images[~images["image_id"].astype(str).isin(set(review["image_id"].astype(str)))]
    sort = [building, "rank"] if "rank" in todo.columns else [building]
    todo = todo.sort_values(sort, kind="mergesort")
    return todo.drop_duplicates("image_id").reset_index(drop=True)  # an image used for two buildings is shown once

def page_rows(image_ids: list[str], rejects: set[int]) -> pd.DataFrame:
    """Review rows for one page. Image k (1-based) is rejected if k is in `rejects`."""
    now = datetime.now().isoformat(timespec="seconds")
    return pd.DataFrame({
        "image_id": [str(i) for i in image_ids],
        "shows_facade": [k + 1 not in rejects for k in range(len(image_ids))],
        "reviewed_at": now,
    })

def append_rows(path: Path | str, rows: pd.DataFrame) -> None:
    """Append rows to the review file, creating it with a header if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows[COLUMNS].to_csv(path, mode="a", header=not path.exists(), index=False)

def remove_rows(path: Path | str, image_ids: list[str]) -> None:
    """Remove rows (undo the last page)."""
    review = load_review(path)
    review[~review["image_id"].isin([str(i) for i in image_ids])].to_csv(path, index=False)

def agreement(predicted, truth) -> dict:
    """Precision and recall of an automatic keep decision against manual judgements."""
    predicted = np.asarray(predicted, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    tp = int((predicted & truth).sum())
    return {
        "kept": int(predicted.sum()),
        "kept that show facade (precision)": tp / predicted.sum() if predicted.any() else np.nan,
        "facade images kept (recall)": tp / truth.sum() if truth.any() else np.nan,
        "accuracy": float((predicted == truth).mean()),
    }

def one_building_per_image(images: pd.DataFrame, building: str) -> tuple[pd.DataFrame, int, int]:
    """Assign each image to a single building.

    With a fan of lines of sight, one image can see two buildings first and be selected
    for both. If they have the same label, the row with the smallest facade angle (then
    distance) is kept. If the labels differ, the image is dropped, since it has no single
    correct label. Returns the images and the numbers of merged and dropped images.
    """
    dup = images["image_id"].duplicated(keep=False)
    if not dup.any():
        return images, 0, 0
    n_labels = images[dup].groupby("image_id")["label"].nunique()
    conflict = set(n_labels[n_labels > 1].index)
    out = images[~images["image_id"].isin(conflict)]
    sort = [c for c in ("image_id", "angle_deg", "distance_m") if c in out.columns]
    out = out.sort_values(sort, kind="mergesort").drop_duplicates("image_id", keep="first")
    merged = int(images[dup]["image_id"].nunique()) - len(conflict)
    return out.reset_index(drop=True), merged, len(conflict)

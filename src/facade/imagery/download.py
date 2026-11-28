"""Download the selected images with fallback to the next-ranked image (#19)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from facade.imagery.quality import grey_stats, is_faulty

LICENCE = "CC BY-SA 4.0"


def download_ranked(ranked: pd.DataFrame, client, images_dir: Path | str, building: str, *,
                    max_per_building: int, size: int, min_brightness: float,
                    min_contrast: float, progress_every: int = 0) -> pd.DataFrame:
    """Go through each building's images in rank order until `max_per_building` are usable.

    Images already on disk are not downloaded again. Faulty images (too dark or
    too uniform) and failed downloads are skipped, and the next image is tried.
    Returns one row per image tried, with `status` ok, faulty or failed, and
    `downloaded` True for images fetched in this run.
    """
    images_dir = Path(images_dir)
    rows = []
    ordered = ranked.sort_values([building, "rank"], kind="mergesort")
    for _, group in ordered.groupby(building, sort=False):
        kept = 0
        for _, img in group.iterrows():
            if kept >= max_per_building:
                break
            image_id = str(img["image_id"])
            path = images_dir / f"{image_id}.jpg"
            row = img.to_dict()
            row.update(downloaded=False, brightness=None, contrast=None, error=None)
            try:
                row["downloaded"] = client.download_image(
                    image_id, path, size=size, url=img.get("thumb_1024_url"))
                mean, std = grey_stats(path)
                row.update(brightness=round(mean, 1), contrast=round(std, 1))
                row["status"] = "faulty" if is_faulty(mean, std, min_brightness, min_contrast) else "ok"
            except (requests.RequestException, KeyError, OSError) as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:200])
            kept += row["status"] == "ok"
            rows.append(row)
            if progress_every and len(rows) % progress_every == 0:
                print(f"{len(rows)} images tried")
    return pd.DataFrame(rows)


def attribution_manifest(log: pd.DataFrame) -> pd.DataFrame:
    """One row per image stored on disk, with photographer, date, link and licence."""
    on_disk = log[log["status"] != "failed"].drop_duplicates("image_id")
    out = on_disk[["image_id", "username", "captured", "image_url"]].copy()
    out["licence"] = LICENCE
    return out.reset_index(drop=True)

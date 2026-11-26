"""Select the Mapillary images that show each building's facade best (issue #18).

Sun et al. (2025) place the camera on the line of sight perpendicular to the
building and request an image with that heading. Mapillary cannot render an image
for a chosen position and heading, so we pick from the images that exist: an image
is kept when the camera looks towards the building (small angle between camera
heading and the bearing camera -> building) and stands within a distance window.

SEFRAK gives one point per building, not a footprint, so the check is
"camera looks at the building", not "line of sight perpendicular to the facade".
The minimum distance removes the closest, most oblique views (decision D13).

Distances and bearings are computed in the metric CRS (D7). Grid bearings are
corrected for meridian convergence, because Mapillary headings refer to true north.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Proj, Transformer

def grid_bearing(dx, dy):
    """Bearing clockwise from grid north (0-360) of the vector (dx, dy)."""
    return np.degrees(np.arctan2(dx, dy)) % 360

def meridian_convergence(x, y, crs_metric: str):
    """Angle (deg) to add to a grid bearing to get a true bearing at (x, y)."""
    lon, lat = Transformer.from_crs(crs_metric, 4326, always_xy=True).transform(x, y)
    return np.asarray(Proj(crs_metric).get_factors(lon, lat).meridian_convergence)

def angle_difference(a, b):
    """Smallest absolute difference between two directions in degrees (0-180)."""
    d = (np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) % 360
    return np.minimum(d, 360 - d)

def camera_heading(df: pd.DataFrame) -> pd.Series:
    """Mapillary's corrected heading where available, otherwise the raw compass angle."""
    computed = df.get("computed_compass_angle", pd.Series(np.nan, index=df.index))
    raw = df.get("compass_angle", pd.Series(np.nan, index=df.index))
    return pd.to_numeric(computed, errors="coerce").fillna(pd.to_numeric(raw, errors="coerce"))

def add_view_geometry(df: pd.DataFrame, bx, by, crs_metric: str | None = None) -> pd.DataFrame:
    """Add heading, bearing camera -> building, view angle and distance.

    `bx`, `by` are the building coordinates for each row (same CRS as cam_x, cam_y).
    With `crs_metric` given, bearings are converted from grid north to true north.
    """
    out = df.copy()
    bx = np.asarray(bx, dtype=float)
    by = np.asarray(by, dtype=float)
    dx = bx - out["cam_x"].to_numpy(dtype=float)
    dy = by - out["cam_y"].to_numpy(dtype=float)
    bearing = grid_bearing(dx, dy)
    if crs_metric is not None and len(out):
        bearing = (bearing + meridian_convergence(bx, by, crs_metric)) % 360
    out["heading_deg"] = camera_heading(out)
    out["bearing_deg"] = bearing
    out["angle_deg"] = angle_difference(out["heading_deg"], bearing)
    out["distance_m"] = np.hypot(dx, dy)
    return out

def prepare_candidates(candidates: pd.DataFrame, buildings, building: str,
                       crs_metric: str) -> pd.DataFrame:
    """Join candidate images with building points and add view geometry.

    `buildings` is a GeoDataFrame with `building` and `label` columns. Polygons are
    reduced to their centroid. Building IDs are compared as strings.
    """
    b = buildings.to_crs(crs_metric)
    pts = b.geometry.where(b.geom_type == "Point", b.geometry.centroid)
    b = pd.DataFrame({building: b[building].astype(str), "label": b["label"],
                      "bx": pts.x, "by": pts.y})
    c = candidates.assign(**{building: candidates[building].astype(str)})
    c = c.merge(b, on=building, how="inner", validate="many_to_one")
    return add_view_geometry(c, c["bx"], c["by"], crs_metric)

def rank(df: pd.DataFrame, building: str, angle_bin_deg: float) -> pd.DataFrame:
    """Sort images within each building: most frontal, then closest, then most recent.

    Angles are compared in bins of `angle_bin_deg`, so 3.1 deg does not beat 3.4 deg
    when the second image is much closer.
    """
    out = df.copy()
    out["_angle_bin"] = np.floor(out["angle_deg"] / angle_bin_deg) if angle_bin_deg > 0 else out["angle_deg"]
    out = out.sort_values(
        [building, "_angle_bin", "distance_m", "captured_at"],
        ascending=[True, True, True, False], kind="mergesort")
    return out.drop(columns="_angle_bin")

def one_per_sequence(ranked: pd.DataFrame, building: str) -> pd.DataFrame:
    """Keep the best-ranked image per building and sequence. Input must already be ranked."""
    return ranked.drop_duplicates([building, "sequence"], keep="first")

def limit_per_building(ranked: pd.DataFrame, building: str, n: int) -> pd.DataFrame:
    """Keep the first `n` images per building. Input must already be ranked."""
    return ranked.groupby(building, sort=False).head(n)

def select_images(df: pd.DataFrame, building: str, *, camera_types, min_distance_m: float,
                  max_distance_m: float, max_angle_deg: float, angle_bin_deg: float,
                  max_images_per_building: int, return_ranked: bool = False):
    """Apply all selection steps to candidates that already have view geometry.

    Returns the selected images (with `rank` 1..n per building) and an attrition
    table with images and buildings left after each step (input to #22). With
    `return_ranked=True`, also returns every image that passed the filters and
    sequence thinning, ranked but not limited, so later steps (#19) can fall back
    to the next image when a selected one turns out to be unusable.
    """
    steps = []

    def log(name, d):
        steps.append({"step": name, "images": len(d), "buildings": d[building].nunique()})

    log("candidates", df)
    df = df[df["camera_type"].isin(camera_types)]
    log("camera type", df)
    df = df[df["heading_deg"].notna()]
    log("has heading", df)
    df = df[df["distance_m"].between(min_distance_m, max_distance_m)]
    log("distance window", df)
    df = df[df["angle_deg"] <= max_angle_deg]
    log("view angle", df)
    ranked = rank(df, building, angle_bin_deg)
    ranked = one_per_sequence(ranked, building)
    log("one per sequence", ranked)
    ranked = ranked.copy()
    ranked["rank"] = ranked.groupby(building, sort=False).cumcount() + 1
    selected = ranked[ranked["rank"] <= max_images_per_building]
    log("max per building", selected)
    selected = selected.reset_index(drop=True)
    if return_ranked:
        return selected, pd.DataFrame(steps), ranked.reset_index(drop=True)
    return selected, pd.DataFrame(steps)
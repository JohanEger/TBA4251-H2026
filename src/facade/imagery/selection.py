"""Select the Mapillary images that show each building's facade best (#18, #26).

Sun et al. (2025) place the camera on the line of sight perpendicular to the
building and request an image with that heading. Mapillary cannot render an image
for a chosen position and heading, so we pick from the images that exist.

Two methods are available:

- footprint (D14): the camera's line of sight is cast along its heading against
  FKB-Bygning footprints. The first building hit must be the image's own building,
  and the angle between the line of sight and the wall normal must be small.
- point (D13): the angle between camera heading and the bearing to the SEFRAK
  point must be small. This checks that the camera looks at the building, not
  that it sees the facade from the front.

Distances and bearings are computed in the metric CRS (D7). Mapillary headings refer
to true north and are corrected for meridian convergence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shapely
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

def wall_angle(polygon, px: float, py: float, dx: float, dy: float) -> float:
    """Angle (deg) between direction (dx, dy) and the normal of the wall nearest (px, py).

    0 means the line of sight meets the wall head-on, 90 means it runs along it.
    """
    best, angle = np.inf, np.nan
    for ring in shapely.get_parts(shapely.boundary(polygon)):
        xy = shapely.get_coordinates(ring)
        a, b = xy[:-1], xy[1:]
        e = b - a
        length2 = (e ** 2).sum(axis=1)
        ok = length2 > 0
        if not ok.any():
            continue
        a, e, length2 = a[ok], e[ok], length2[ok]
        t = np.clip(((px - a[:, 0]) * e[:, 0] + (py - a[:, 1]) * e[:, 1]) / length2, 0, 1)
        d2 = (a[:, 0] + t * e[:, 0] - px) ** 2 + (a[:, 1] + t * e[:, 1] - py) ** 2
        i = int(np.argmin(d2))
        if d2[i] < best:
            best = d2[i]
            sin_a = abs(dx * e[i, 0] + dy * e[i, 1]) / np.sqrt(length2[i])
            angle = float(np.degrees(np.arcsin(min(sin_a, 1.0))))
    return angle


def add_facade_geometry(df: pd.DataFrame, footprints, building: str,
                        crs_metric: str | None = None, max_range_m: float = 30.0) -> pd.DataFrame:
    """Cast each camera's line of sight along its heading and find the first building hit.

    `footprints` is a GeoDataFrame with `building` IDs and polygons for all buildings
    that can block the view, in the same CRS as cam_x, cam_y. Adds

        hit_status    target (first hit is the image's building), other (another
                      building is in the way), none (nothing within range), inside
                      (camera stands inside a footprint) or no heading
        hit_building  building number of the first building hit
        distance_m    distance from camera to the facade along the line of sight
        angle_deg     angle between the line of sight and the normal of the wall hit
                      (0 = head-on), only for status target
        heading_deg, bearing_deg (both the camera heading, from true north)

    With `crs_metric` given, headings are converted from true north to grid north.
    """
    out = df.copy()
    n = len(out)
    heading = camera_heading(out).to_numpy(dtype=float)
    cx = out["cam_x"].to_numpy(dtype=float)
    cy = out["cam_y"].to_numpy(dtype=float)
    out["heading_deg"] = heading
    out["bearing_deg"] = heading
    status = np.full(n, "no heading", dtype=object)
    hit_building = np.full(n, None, dtype=object)
    distance = np.full(n, np.nan)
    angle = np.full(n, np.nan)

    valid = np.flatnonzero(~np.isnan(heading))
    if len(valid):
        grid = heading[valid]
        if crs_metric is not None:
            grid = grid - meridian_convergence(cx[valid], cy[valid], crs_metric)
        rad = np.radians(grid)
        dx, dy = np.sin(rad), np.cos(rad)
        x0, y0 = cx[valid], cy[valid]
        cams = shapely.points(x0, y0)
        rays = shapely.linestrings(np.stack(
            [np.column_stack([x0, y0]), np.column_stack([x0 + max_range_m * dx, y0 + max_range_m * dy])],
            axis=1))
        status[valid] = "none"

        geoms = np.asarray(footprints.geometry.values)
        ids = footprints[building].astype(str).to_numpy()
        tree = shapely.STRtree(geoms)

        ri, pj = tree.query(rays, predicate="intersects")
        if len(ri):
            inter = shapely.intersection(rays[ri], shapely.boundary(geoms[pj]))
            d = shapely.distance(cams[ri], inter)
            pairs = pd.DataFrame({"ray": ri, "poly": pj, "d": d})
            pairs = pairs[pairs["d"].notna()]  # line inside a polygon without crossing its edge
        if len(ri) and len(pairs):
            first = pairs.loc[pairs.groupby("ray")["d"].idxmin()]
            r, p = first["ray"].to_numpy(), first["poly"].to_numpy()
            rows = valid[r]
            hit_building[rows] = ids[p]
            distance[rows] = first["d"].to_numpy()
            target = out[building].astype(str).to_numpy()
            is_target = ids[p] == target[rows]
            status[rows] = np.where(is_target, "target", "other")

            hit_pts = shapely.get_coordinates(shapely.shortest_line(cams[r], inter[first.index])) \
                .reshape(-1, 2, 2)[:, 1, :]
            for k in np.flatnonzero(is_target):
                angle[rows[k]] = wall_angle(geoms[p[k]], hit_pts[k, 0], hit_pts[k, 1], dx[r[k]], dy[r[k]])

        inside, _ = tree.query(cams, predicate="within")
        status[valid[np.unique(inside)]] = "inside"
        angle[valid[np.unique(inside)]] = np.nan

    out["hit_status"] = status
    out["hit_building"] = hit_building
    out["distance_m"] = distance
    out["angle_deg"] = angle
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
                  max_images_per_building: int, return_ranked: bool = False,
                  hit_column: str | None = None):
    """Apply all selection steps to candidates that already have view geometry.

    Returns the selected images (with `rank` 1..n per building) and an attrition
    table with images and buildings left after each step (input to #22). With
    `return_ranked=True`, also returns every image that passed the filters and
    sequence thinning, ranked but not limited, so later steps (#19) can fall back
    to the next image when a selected one turns out to be unusable. With `hit_column`
    (footprint method, D14), only rows whose line of sight hits the image's own 
    building first (value "target") are kept.
    """
    steps = []

    def log(name, d):
        steps.append({"step": name, "images": len(d), "buildings": d[building].nunique()})

    log("candidates", df)
    df = df[df["camera_type"].isin(camera_types)]
    log("camera type", df)
    df = df[df["heading_deg"].notna()]
    log("has heading", df)
    if hit_column is not None:
        df = df[df[hit_column] == "target"]
        log("line of sight hits building", df)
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

def settings_from_config(cfg, method: str | None = None) -> dict:
    """Keyword arguments for `select_images` for the configured (or given) method."""
    sel = cfg["selection"]
    m = sel[method or sel["method"]]
    return dict(camera_types=sel["camera_types"], min_distance_m=m["min_distance_m"],
                max_distance_m=m["max_distance_m"], max_angle_deg=m["max_angle_deg"],
                angle_bin_deg=sel["angle_bin_deg"],
                max_images_per_building=cfg["mapillary"]["max_images_per_building"])
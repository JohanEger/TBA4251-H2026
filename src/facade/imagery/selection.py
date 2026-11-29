"""Select the Mapillary images that show each building's facade best (D13, D14).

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

def wall_angle(polygon, px: float, py: float, dx: float, dy: float,
               min_length_m: float = 0.0) -> float:
    """Angle (deg) between direction (dx, dy) and the normal of the wall nearest (px, py).

    0 means the line of sight meets the wall head-on, 90 means it runs along it.
    Edges shorter than `min_length_m` are ignored, so a line running along a facade
    that clips a small step in the outline is measured against the facade, not the
    step. If no edge is long enough, all edges are used.
    """
    best, angle = np.inf, np.nan
    for min_len2 in ((min_length_m ** 2, 1e-12) if min_length_m > 0 else (1e-12,)):
        for ring in shapely.get_parts(shapely.boundary(polygon)):
            xy = shapely.get_coordinates(ring)
            a, b = xy[:-1], xy[1:]
            e = b - a
            length2 = (e ** 2).sum(axis=1)
            ok = length2 >= min_len2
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
        if np.isfinite(best):
            break
    return angle

def snap_cameras(x, y, geoms, tree, tolerance_m: float):
    """Move cameras that lie just inside a footprint out to its nearest wall.

    Camera positions are a few metres off and FKB outlines follow the eaves, so a
    camera walking along a facade often ends up inside the building. Cameras at most
    `tolerance_m` inside are moved 0.1 m outside the nearest edge. Returns new x, y
    and a flag for cameras still inside a footprint (deeper, or moved into another one).
    """
    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    for _ in range(2):  # a second pass catches cameras moved into an adjacent building
        cams = shapely.points(x, y)
        i, j = tree.query(cams, predicate="within")
        if not len(i):
            break
        edge = shapely.boundary(geoms[j])
        depth = shapely.distance(cams[i], edge)
        near = shapely.get_coordinates(shapely.shortest_line(cams[i], edge)).reshape(-1, 2, 2)[:, 1, :]
        move = depth <= tolerance_m
        vx, vy = near[:, 0] - x[i], near[:, 1] - y[i]
        norm = np.hypot(vx, vy)
        norm[norm == 0] = 1.0
        x[i[move]] = near[move, 0] + 0.1 * vx[move] / norm[move]
        y[i[move]] = near[move, 1] + 0.1 * vy[move] / norm[move]
    inside = np.zeros(len(x), dtype=bool)
    i, _ = tree.query(shapely.points(x, y), predicate="within")
    inside[i] = True
    return x, y, inside

def add_facade_geometry(df: pd.DataFrame, footprints, building: str,
                        crs_metric: str | None = None, max_range_m: float = 30.0,
                        fan_half_width_deg: float = 0.0, fan_step_deg: float = 2.5,
                        inside_tolerance_m: float = 0.0,
                        min_wall_length_m: float = 0.0) -> pd.DataFrame:
    """Cast a fan of lines of sight from each camera and find what each one hits first.

    Lines are cast every `fan_step_deg` within +-`fan_half_width_deg` of the camera
    heading, up to `max_range_m`. The image's building counts as seen if at least one
    line hits it before any other building. The line closest to the image centre is
    used for distance and facade angle (walls shorter than `min_wall_length_m` are
    ignored for the angle, see `wall_angle`). `footprints` is a GeoDataFrame with `building`
    IDs and polygons for all buildings that can block the view, in the same CRS as
    cam_x, cam_y. Adds

        hit_status    target (building seen), other (other buildings in the way on
                      every line that reaches it, or only other buildings hit), none
                      (nothing within range), inside (camera inside a footprint) or
                      no heading
        hit_building  first building hit by the central line, or the target if seen
        offset_deg    angle from the image centre to the line used (target only)
        distance_m    distance from camera to the facade along that line
        angle_deg     angle between that line and the normal of the wall it hits
                      (0 = head-on), target only
        snapped       camera moved out of a footprint (see `snap_cameras`)
        heading_deg, bearing_deg (camera heading, and direction of the line used,
                      both from true north)

    With `crs_metric` given, headings are converted from true north to grid north.
    """
    out = df.copy()
    n = len(out)
    heading = camera_heading(out).to_numpy(dtype=float)
    cx = out["cam_x"].to_numpy(dtype=float)
    cy = out["cam_y"].to_numpy(dtype=float)
    status = np.full(n, "no heading", dtype=object)
    hit_building = np.full(n, None, dtype=object)
    offset = np.full(n, np.nan)
    distance = np.full(n, np.nan)
    angle = np.full(n, np.nan)
    snapped = np.zeros(n, dtype=bool)

    geoms = np.asarray(footprints.geometry.values)
    ids = footprints[building].astype(str).to_numpy()
    tree = shapely.STRtree(geoms)
    target_all = out[building].astype(str).to_numpy()

    valid = np.flatnonzero(~np.isnan(heading))
    if len(valid):
        x0, y0, inside = snap_cameras(cx[valid], cy[valid], geoms, tree, inside_tolerance_m)
        snapped[valid] = (x0 != cx[valid]) | (y0 != cy[valid])
        status[valid] = np.where(inside, "inside", "none")
        cast = np.flatnonzero(~inside)           # positions in `valid`
        grid = heading[valid][cast]
        if crs_metric is not None and len(cast):
            grid = grid - meridian_convergence(x0[cast], y0[cast], crs_metric)

        steps = int(round(fan_half_width_deg / fan_step_deg)) if fan_half_width_deg > 0 else 0
        offsets = np.arange(-steps, steps + 1) * fan_step_deg
        img = np.repeat(cast, len(offsets))      # position in `valid` for each line
        off = np.tile(offsets, len(cast))
        rad = np.radians(np.repeat(grid, len(offsets)) + off)
        dx, dy = np.sin(rad), np.cos(rad)
        lx, ly = x0[img], y0[img]
        cams = shapely.points(lx, ly)
        rays = shapely.linestrings(np.stack(
            [np.column_stack([lx, ly]), np.column_stack([lx + max_range_m * dx, ly + max_range_m * dy])],
            axis=1)) if len(img) else np.array([])

        ri, pj = tree.query(rays, predicate="intersects") if len(img) else (np.array([], int),) * 2
        pairs = pd.DataFrame({"ray": ri, "poly": pj})
        if len(pairs):
            inter = shapely.intersection(rays[ri], shapely.boundary(geoms[pj]))
            pairs["d"] = shapely.distance(cams[ri], inter)
            pairs = pairs[pairs["d"].notna()]  # line inside a polygon without crossing its edge
        if len(pairs):
            first = pairs.loc[pairs.groupby("ray")["d"].idxmin()]
            r = first["ray"].to_numpy()
            p = first["poly"].to_numpy()
            rows = valid[img[r]]
            hits = pd.DataFrame({"row": rows, "ray": r, "poly": p, "d": first["d"].to_numpy(),
                                 "off": off[r], "target": ids[p] == target_all[rows],
                                 "inter": first.index.to_numpy()})
            hits["abs_off"] = hits["off"].abs()

            # Lines that hit something: status other unless a line hits the target first
            central = hits.sort_values(["row", "abs_off"]).drop_duplicates("row")
            status[central["row"]] = "other"
            hit_building[central["row"]] = ids[central["poly"]]

            seen = hits[hits["target"]].sort_values(["row", "abs_off", "off"]).drop_duplicates("row")
            rows_t = seen["row"].to_numpy()
            status[rows_t] = "target"
            hit_building[rows_t] = target_all[rows_t]
            offset[rows_t] = seen["off"].to_numpy()
            distance[rows_t] = seen["d"].to_numpy()
            rt = seen["ray"].to_numpy()
            pt = shapely.get_coordinates(shapely.shortest_line(
                cams[rt], inter[seen["inter"].to_numpy()])).reshape(-1, 2, 2)[:, 1, :]
            for k in range(len(seen)):
                angle[rows_t[k]] = wall_angle(geoms[seen["poly"].iat[k]], pt[k, 0], pt[k, 1],
                                              dx[rt[k]], dy[rt[k]], min_wall_length_m)

    out["heading_deg"] = heading
    out["bearing_deg"] = (heading + np.nan_to_num(offset)) % 360
    out["hit_status"] = status
    out["hit_building"] = hit_building
    out["offset_deg"] = offset
    out["distance_m"] = distance
    out["angle_deg"] = angle
    out["snapped"] = snapped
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
    table with images and buildings left after each step (input to the attrition summary). With
    `return_ranked=True`, also returns every image that passed the filters and
    sequence thinning, ranked but not limited, so the download step can fall back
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

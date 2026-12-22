"""Heightmap: load elevation, pick sea level, carve water, export for Terrain Builder."""
from __future__ import annotations

import csv

import numpy as np
from scipy import ndimage

from . import osm, raster
from .grid import TB_EASTING

FT = 0.3048


def load_dem(proj):
    files = sorted(p for p in (proj.raw / "dem").iterdir() if p.suffix.lower() in (".tif", ".tiff", ".img"))
    if not files:
        raise SystemExit("No elevation in data/raw/dem. Run: rhineberg fetch dem")
    z = raster.warp_files(files, proj, proj.grid)
    z[(z < -500) | (z > 9000)] = np.nan
    gap = np.isnan(z)
    if gap.mean() > 0.02:
        raise SystemExit(f"Elevation covers only {100 * (1 - gap.mean()):.0f}% of the map. "
                         "Old tiles from another map center, or a missing file?")
    if gap.any():
        idx = ndimage.distance_transform_edt(gap, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    if proj.cfg["terrain"]["dem_units"] == "ft":
        z = z * FT
    return z


def pick_sea_level(bodies, cfg):
    if cfg["sea_level_m"] != "auto":
        return float(cfg["sea_level_m"])
    big = [b["level"] for b in bodies if b["area_ha"] >= cfg["sea_min_area_ha"]]
    return min(big) if big else None


def smooth_patches(z, proj, areas):
    yy, xx = np.mgrid[0:proj.grid, 0:proj.grid]
    x = (xx + 0.5) * proj.cell
    y = proj.size - (yy + 0.5) * proj.cell
    for a in areas:
        cx, cy = proj.lonlat_to_game(a["lon"], a["lat"])
        r = a["radius_m"]
        blur = ndimage.gaussian_filter(z, max(1.0, r / proj.cell / 3))
        w = np.clip(1.5 - np.hypot(x - cx, y - cy) / r, 0, 1)
        z = z * (1 - w) + blur * w
    return z


def carve(z, water, proj):
    """Returns (game heights, list of water bodies, sea level in real meters)."""
    cfg = proj.cfg["terrain"]
    ids = raster.burn([(f.geom, i + 1) for i, f in enumerate(water)], proj, proj.grid)
    bodies = []
    for i, f in enumerate(water):
        m = ids == i + 1
        if not m.any():
            continue
        # The lidar has flattened water, so the median is the real surface
        bodies.append(dict(idx=i + 1, id=f.id, name=f.tags.get("name", ""),
                           level=float(np.median(z[m])),
                           area_ha=float(m.sum()) * proj.cell ** 2 / 1e4, geom=f.geom))
    sea = pick_sea_level(bodies, cfg)
    if sea is None:
        # No usable water: keep the whole map safely dry
        sea = float(z.min()) - 5
    out = z - sea
    wet = np.zeros(ids.shape, bool)
    for b in bodies:
        b["game_level"] = b["level"] - sea
        b["kind"] = "sea" if b["game_level"] <= cfg["sea_tolerance_m"] else "pond"
        m = ids == b["idx"]
        wet |= m
        if b["kind"] == "sea":
            b["game_level"] = 0.0
    # Distance to dry land across all water, so split river polygons don't leave ridges
    depth = np.minimum(ndimage.distance_transform_edt(wet) * proj.cell * cfg["shore_slope"],
                       cfg["max_depth_m"])
    out[~wet] = np.maximum(out[~wet], cfg["min_land_m"])
    for b in bodies:
        m = ids == b["idx"]
        out[m] = b["game_level"] - np.maximum(depth[m], 0.4)
    return out, bodies, sea


def write_asc(path, z, proj):
    with open(path, "w", newline="\n") as f:
        f.write(f"ncols         {proj.grid}\nnrows         {proj.grid}\n"
                f"xllcorner     {TB_EASTING:.6f}\nyllcorner     0.000000\n"
                f"cellsize      {proj.cell:.6f}\nNODATA_value  -9999\n")
        np.savetxt(f, z, fmt="%.2f")


def run(proj, feats):
    cfg = proj.cfg["terrain"]
    z = load_dem(proj)
    if cfg["smooth_sigma_cells"]:
        z = ndimage.gaussian_filter(z, cfg["smooth_sigma_cells"])
    z = smooth_patches(z, proj, cfg["smooth_areas"])
    game, bodies, sea = carve(z, osm.water_areas(feats), proj)
    write_asc(proj.build / "terrain.asc", game, proj)
    np.save(proj.build / "heights.npy", game.astype(np.float32))
    with open(proj.build / "water_bodies.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "name", "osm_id", "area_ha", "real_level_m", "game_level_m", "game_x", "game_y"])
        for b in sorted(bodies, key=lambda b: -b["area_ha"]):
            c = b["geom"].representative_point()
            w.writerow([b["kind"], b["name"], b["id"], f"{b['area_ha']:.2f}", f"{b['level']:.2f}",
                        f"{b['game_level']:.2f}", f"{c.x:.0f}", f"{c.y:.0f}"])
    ponds = sum(b["kind"] == "pond" for b in bodies)
    print(f"  sea level = {sea:.2f} m real. Game heights {game.min():.1f} to {game.max():.1f} m. "
          f"{len(bodies) - ponds} water bodies are sea, {ponds} need water objects.")
    return game

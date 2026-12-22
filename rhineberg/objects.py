"""Object lists for Terrain Builder, plus road guide lines."""
from __future__ import annotations

import csv

import numpy as np
import shapefile
import yaml
from scipy.spatial import cKDTree

from . import raster
from .buildings import _roll
from .grid import TB_EASTING
from .surface import WOOD_TYPES


def tb_line(name, x, y, yaw=0.0, scale=1.0, z=0.0):
    """name; x; y; yaw; pitch; roll; scale; height. Import as RELATIVE height."""
    return f'"{name}";{x + TB_EASTING:.3f};{y:.3f};{yaw:.2f};0.00;0.00;{scale:.3f};{z:.3f};\n'


def pick_model(b, models, seed):
    if b.area > models["hand_place_over_m2"]:
        return None
    names = next((r["names"] for r in models["rules"] if b.kind in r["kinds"]), None)
    if names is None:
        names = next((r["names"] for r in models["by_area"] if b.area <= r["max"]),
                     models["by_area"][-1]["names"])
    return names[int(_roll(seed, b.id + "model") * len(names))]


def write_buildings(proj, blds, models):
    hand, n = [], 0
    with open(proj.build / "objects_buildings.txt", "w", newline="\r\n") as f:
        for b in blds:
            if not b.kept:
                continue
            name = pick_model(b, models, proj.cfg["seed"])
            if name is None:
                hand.append(b)
                continue
            f.write(tb_line(name, b.x, b.y, b.yaw))
            n += 1
    with open(proj.build / "hand_place.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "name", "kind", "area_m2", "length_m", "width_m", "game_x", "game_y", "yaw"])
        for b in sorted(hand, key=lambda b: -b.area):
            w.writerow([b.id, b.tags.get("name", ""), b.kind, f"{b.area:.0f}", f"{b.length:.0f}",
                        f"{b.width:.0f}", f"{b.x:.1f}", f"{b.y:.1f}", f"{b.yaw:.0f}"])
    print(f"  {n} buildings exported, {len(hand)} big ones left for hand placement")


def scatter_trees(proj, g, blds):
    """Jittered grid: natural looking, never two trunks on top of each other."""
    c = proj.cfg["trees"]
    s = c["spacing_m"]
    rng = np.random.default_rng(proj.cfg["seed"])
    k = int(proj.size // s)
    gx, gy = np.meshgrid(np.arange(k), np.arange(k))
    x = ((gx + 0.5 + rng.uniform(-0.42, 0.42, gx.shape)) * s).ravel()
    y = ((gy + 0.5 + rng.uniform(-0.42, 0.42, gy.shape)) * s).ravel()
    ok = raster.sample(g["woods"], proj, x, y)
    near_road = raster.burn([f.geom.buffer(w / 2 + c["clear_road_m"]) for f, _, w in g["roads"]],
                            proj, proj.px) > 0
    ok &= ~raster.sample(near_road, proj, x, y)
    x, y = x[ok], y[ok]
    homes = [(b.x, b.y) for b in blds if b.kept]
    if homes and len(x):
        # Footprint half-length plus clearance, so big buildings clear more
        r = np.array([b.length / 2 for b in blds if b.kept]) + c["clear_building_m"]
        tree = cKDTree(np.c_[x, y])
        hit = [i for lst in tree.query_ball_point(homes, r) for i in lst]
        keep = np.ones(len(x), bool)
        keep[hit] = False
        x, y = x[keep], y[keep]
    return x, y, raster.sample(g["kind"], proj, x, y), rng


def write_trees(proj, g, blds, models):
    for old in proj.build.glob("objects_trees_*.txt"):
        old.unlink()
    x, y, kind, rng = scatter_trees(proj, g, blds)
    names = np.empty(len(x), object)
    for i, t in enumerate(WOOD_TYPES):
        m = kind == i
        if t and m.any():
            mix = models["trees"][t]
            p = np.array(list(mix.values()), float)
            names[m] = rng.choice(list(mix), m.sum(), p=p / p.sum())
    yaw, scale = rng.uniform(0, 360, len(x)), rng.uniform(0.85, 1.15, len(x))
    chunk = proj.cfg["trees"]["chunk_lines"]
    for part, a in enumerate(range(0, len(x), chunk), 1):
        with open(proj.build / f"objects_trees_{part:02d}.txt", "w", newline="\r\n") as f:
            f.writelines(tb_line(names[i], x[i], y[i], yaw[i], scale[i])
                         for i in range(a, min(a + chunk, len(x))))
    print(f"  {len(x):,} trees")
    return x, y


def write_road_guides(proj, roads):
    """Reference lines for the Road Tool. DayZ roads are model parts, not shapefiles."""
    with shapefile.Writer(str(proj.build / "road_guides"), shapeType=shapefile.POLYLINE) as w:
        w.field("KIND", "C", 16)
        w.field("NAME", "C", 80)
        w.field("REF", "C", 20)
        w.field("OSM_ID", "C", 20)
        for f, kind, _ in roads:
            lines = getattr(f.geom, "geoms", [f.geom])
            parts = [[(x + TB_EASTING, y) for x, y in ln.coords] for ln in lines if ln.geom_type == "LineString"]
            if parts:
                w.line(parts)
                w.record(kind, f.tags.get("name", "")[:80], f.tags.get("ref", "")[:20], f.id)


def load_models(proj):
    return yaml.safe_load((proj.root / "models.yaml").read_text())

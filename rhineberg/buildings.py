"""Decide which of today's buildings were there in 1982."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import Point

from . import raster

KEEP = {"match", "town", "shed", "manual", "restored", "unknown"}
COLORS = {  # overlay colors, RGB
    "match": (0, 170, 0), "town": (0, 110, 220), "shed": (110, 200, 110),
    "manual": (160, 0, 200), "restored": (255, 140, 0), "unknown": (120, 120, 120),
    "no_match": (225, 0, 0), "thinned": (255, 120, 160), "type": (130, 0, 0),
}
HELP = {
    "match": "1982 square next to it", "town": "inside the 1982 town tint",
    "shed": "small, near a kept house", "manual": "from manual/overrides.csv",
    "restored": "1982 square, nothing there today", "unknown": "no topo sheet here",
    "no_match": "no 1982 square nearby", "thinned": "cut by density setting",
    "type": "building type you excluded",
}


@dataclass
class Building:
    id: str
    x: float
    y: float
    length: float
    width: float
    yaw: float          # degrees clockwise from north, along the long side
    area: float
    tags: dict
    geom: object = None
    status: str = ""
    review: str = ""

    @property
    def kept(self):
        return self.status in KEEP

    @property
    def kind(self):
        t = self.tags
        for v in (t.get("amenity"), t.get("shop") and "shop", t.get("building")):
            if v and v != "yes":
                return v
        return "yes"


def measure(f):
    rect = f.geom.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return None
    p = np.array(rect.exterior.coords)[:3]
    a, b = p[1] - p[0], p[2] - p[1]
    la, lb = np.hypot(*a), np.hypot(*b)
    if lb > la:
        a, la, lb = b, lb, la
    yaw = float(np.degrees(np.arctan2(a[0], a[1])) % 180)
    c = rect.centroid
    return Building(f.id, c.x, c.y, la, lb, yaw, f.geom.area, f.tags, f.geom)


def _roll(seed, bid):
    """Stable 0..1 number per building, so density changes only add or remove."""
    h = hashlib.sha256(f"{seed}:{bid}".encode()).digest()
    return int.from_bytes(h[:4], "big") / 2 ** 32


def load_overrides(path):
    out = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(line for line in f if not line.startswith("#")):
                act = (row["action"] or "").strip().lower()
                if act not in ("keep", "drop"):
                    raise ValueError(f"{path.name}: action must be keep or drop, got {act!r}")
                out[row["id"].strip()] = act
    return out


def classify(blds, info, proj, overrides):
    """Sets status on every building. Returns 1982 squares that nothing matched."""
    c = proj.cfg["buildings"]
    dots = info["dots"] if info else np.zeros((0, 2))
    main = [b for b in blds if b.area >= c["shed_max_m2"]]
    used = np.zeros(len(dots), bool)
    taken = set()
    if len(dots) and main:
        # Closest pairs first. Each square vouches for one building, so a new
        # subdivision can't all hide behind one old farmhouse.
        tree = STRtree([Point(d) for d in dots])
        pairs = []
        for i, b in enumerate(main):
            for j in tree.query(b.geom.buffer(c["match_m"])):
                d = b.geom.distance(tree.geometries[j])
                if d <= c["match_m"]:
                    pairs.append((d, i, j))
        for _, i, j in sorted(pairs):
            if i not in taken and not used[j]:
                taken.add(i)
                used[j] = True
    for i, b in enumerate(main):
        covered = info is not None and raster.sample(info["covered"], proj, b.x, b.y)
        if not covered:
            b.status = "unknown"
        elif i in taken:
            b.status = "match"
        elif raster.sample(info["town"], proj, b.x, b.y):
            b.status = "town"
            if b.area > c["town_drop_over_m2"]:
                b.review = "big building in town, check if it's newer than 1982"
        else:
            b.status = "no_match"
    for b in main:
        if b.kind in c["drop_types"]:
            b.status = "type"
        elif b.status in ("match", "town", "unknown"):
            density = c["town_density"] if b.status == "town" else c["rural_density"]
            if _roll(proj.cfg["seed"], b.id) >= density:
                b.status = "thinned"
    for b in main:
        if b.id in overrides:
            b.status = "manual" if overrides[b.id] == "keep" else "no_match"
    homes = np.array([(b.x, b.y) for b in main if b.kept]).reshape(-1, 2)
    near = cKDTree(homes) if len(homes) else None
    for b in blds:
        if b.area >= c["shed_max_m2"]:
            continue
        ok = near is not None and near.query((b.x, b.y))[0] <= c["shed_with_house_m"]
        b.status = "shed" if ok else "no_match"
        if b.id in overrides:
            b.status = "manual" if overrides[b.id] == "keep" else "no_match"
    return dots[~used]


def restore(lost, info, proj, water):
    out = []
    for i, (x, y) in enumerate(lost):
        bid = f"lost_{x:.0f}_{y:.0f}"
        if not proj.inside(x, y, 10) or raster.sample(water, proj, x, y):
            continue
        yaw = 90.0 * int(_roll(proj.cfg["seed"], bid) * 2)
        out.append(Building(bid, x, y, 11, 8, yaw, 88, {"building": "house"}, status="restored"))
    return out


def overlay(path, blds, lost, rgb, proj):
    n = 2560 if proj.px > 2560 else proj.px
    img = np.full((n, n, 3), 245, np.uint8) if rgb is None else cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA)
    img = (img * 0.55 + 255 * 0.45).astype(np.uint8)
    s = n / proj.size
    for b in blds:
        p = (int(b.x * s), int((proj.size - b.y) * s))
        cv2.circle(img, p, 5 if b.area >= 50 else 3, COLORS[b.status], -1, cv2.LINE_AA)
    for x, y in lost:
        cv2.circle(img, (int(x * s), int((proj.size - y) * s)), 8, (255, 140, 0), 2, cv2.LINE_AA)
    rows = [(k, HELP[k]) for k in COLORS if any(b.status == k for b in blds)]
    h = 34 * (len(rows) + 1) + 20
    cv2.rectangle(img, (10, 10), (640, 10 + h), (255, 255, 255), -1)
    for i, (k, text) in enumerate(rows):
        y = 40 + 34 * i
        cv2.circle(img, (34, y - 6), 9, COLORS[k], -1, cv2.LINE_AA)
        count = sum(b.status == k for b in blds)
        cv2.putText(img, f"{text} ({count})", (56, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 1, cv2.LINE_AA)
    y = 40 + 34 * len(rows)
    cv2.circle(img, (34, y - 6), 9, (255, 140, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"1982 square with no building today ({len(lost)})", (56, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img[..., ::-1])


def run(proj, feats, topo_img, info, water):
    blds = [m for f in feats if "building" in f.tags and f.geom.area >= 8 and (m := measure(f))
            and proj.inside(m.x, m.y, 5)]
    lost = classify(blds, info, proj, load_overrides(proj.root / "manual" / "overrides.csv"))
    if proj.cfg["buildings"]["restore_lost"]:
        blds += restore(lost, info, proj, water)
    overlay(proj.build / "buildings_1982.png", blds, lost, topo_img, proj)
    with open(proj.build / "buildings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "status", "kept", "kind", "area_m2", "game_x", "game_y", "lat", "lon", "review"])
        for b in blds:
            lon, lat = proj.game_to_lonlat(b.x, b.y)
            w.writerow([b.id, b.status, int(b.kept), b.kind, f"{b.area:.0f}", f"{b.x:.1f}", f"{b.y:.1f}",
                        f"{lat:.6f}", f"{lon:.6f}", b.review])
    kept = sum(b.kept for b in blds)
    print(f"  {kept} of {len(blds)} buildings kept. {len(lost)} squares on the 1982 map have no building today.")
    if info is None:
        print("  WARNING: no topo sheets in data/raw/topo, so nothing was filtered by year.")
    elif (gap := 100 * (1 - info["covered"].mean())) > 1:
        print(f"  WARNING: topo sheets miss {gap:.0f}% of the map. Buildings there are kept as 'unknown'.")
    return blds

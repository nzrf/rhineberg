"""A made-up town in the same file formats as the real data. Used by the tests and demo.

Everything here is fake. It's shaped a little like Rhinelander (river, dammed lake,
small town, woods) so each step has something to chew on, but it is not the real place.
"""
from __future__ import annotations

import json

import cv2
import numpy as np
import rasterio
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Point

RIVER, LAKE = 470.0, 474.5


def make(proj, seed=7):
    """Returns the ground truth, so tests can check the answers."""
    rng = np.random.default_rng(seed)
    S = proj.size
    for d in ("dem", "topo", "landcover", "naip"):
        (proj.raw / d).mkdir(parents=True, exist_ok=True)

    river = LineString([(0.42 * S, -60), (0.45 * S, 0.2 * S), (0.38 * S, 0.4 * S), (0.42 * S, 0.55 * S)]).buffer(45)
    lake = Point(0.5 * S, 0.74 * S).buffer(0.13 * S).difference(river)
    pond = Point(0.8 * S, 0.3 * S).buffer(130)
    water = [(river, "Test River"), (lake, "Dam Lake"), (pond, "Pond")]

    els, nid = [], [1000]

    def way(geom, **tags):
        nid[0] += 1
        pts = list(geom.exterior.coords if geom.geom_type == "Polygon" else geom.coords)
        lon, lat = proj.game_to_lonlat([p[0] for p in pts], [p[1] for p in pts])
        ll = [{"lat": float(a), "lon": float(o)} for o, a in zip(lon, lat)]
        if geom.geom_type == "Polygon":
            ll[-1] = dict(ll[0])
        els.append(dict(type="way", id=nid[0], tags=tags, geometry=ll))
        return f"w{nid[0]}"

    for g, name in water:
        way(g, natural="water", name=name)
    roads = [LineString([(0, 0.47 * S), (S, 0.5 * S)]), LineString([(0.62 * S, 0), (0.6 * S, S)])]
    way(roads[0], highway="trunk", name="US Test", ref="US 0")
    way(roads[1], highway="secondary", name="County T")
    cx, cy = 0.62 * S, 0.42 * S
    for i in range(-3, 4):
        way(LineString([(cx - 420, cy + i * 110), (cx + 420, cy + i * 110)]), highway="residential")

    def house(x, y, w=13, h=9, ang=0.0, **tags):
        a = np.radians(ang)
        c = np.array([(-w, -h), (w, -h), (w, h), (-w, h), (-w, -h)]) / 2
        r = c @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + (x, y)
        from shapely.geometry import Polygon
        return way(Polygon(r), building=tags.pop("building", "house"), **tags)

    truth = dict(town=[], old=[], new=[], shed=[], lost=[])
    placed = []

    def free(x, y, gap):
        p = Point(x, y)
        return (all(np.hypot(x - a, y - b) > gap for a, b in placed)
                and all(g.distance(p) > 40 for g, _ in water)
                and all(r.distance(p) > 25 for r in roads)
                and (abs(x - cx) > 620 or abs(y - cy) > 520) and 60 < x < S - 60 and 60 < y < S - 60)

    for i in range(-3, 3):
        for j in range(-8, 9):
            truth["town"].append(house(cx + j * 48, cy + i * 110 + 26))
    truth["mill"] = house(0.5 * S, 0.52 * S, 150, 60, building="industrial", name="Mill")
    dots = [(0.5 * S, 0.52 * S, 60)]
    while len(truth["old"]) < 60:
        x, y = rng.uniform(0, S, 2)
        if not free(x, y, 90):
            continue
        placed.append((x, y))
        ang = rng.uniform(0, 90)
        truth["old"].append(house(x, y, ang=ang))
        if len(truth["old"]) % 3 == 0:
            truth["shed"].append(house(x + 18, y + 10, 6, 5, building="shed"))
        dots.append((x + rng.normal(0, 6), y + rng.normal(0, 6), 13))   # maps aren't exact
    while len(truth["new"]) < 60:
        x, y = rng.uniform(0, S, 2)
        if free(x, y, 90):
            placed.append((x, y))
            truth["new"].append(house(x, y, 16, 11))
    while len(truth["lost"]) < 8:
        x, y = rng.uniform(0, S, 2)
        if free(x, y, 120):
            placed.append((x, y))
            truth["lost"].append((x, y))
            dots.append((x, y, 13))
    (proj.raw / "osm.json").write_text(json.dumps(dict(version=0.6, elements=els)))

    # Elevation, 2 m, with flat water like real hydro-flattened lidar
    pad, res = 40, 2.0
    n = round((S + 2 * pad) / res)
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    t_local = from_origin(-pad, S + pad, res, res)
    hills = gaussian_filter(rng.normal(size=(n // 8 + 1, n // 8 + 1)), 14)
    hills = cv2.resize((hills - hills.min()) / np.ptp(hills), (n, n), interpolation=cv2.INTER_CUBIC)
    z = 476 + 16 * hills
    for (g, _), lev in zip(water, (RIVER, LAKE, 479.0)):
        z[rasterize([g], (n, n), transform=t_local) > 0] = lev
    with rasterio.open(proj.raw / "dem" / "fake.tif", "w", driver="GTiff", width=n, height=n, count=1,
                       dtype="float32", crs=proj.crs,
                       transform=from_origin(proj.x0 - pad, proj.y0 + S + pad, res, res)) as d:
        d.write(z.astype(np.float32), 1)

    # Topo scan: 1 m, tints, contours, road casings, squares and some lettering.
    n = round(S)
    img = np.full((n, n, 3), (252, 250, 242), np.uint8)
    woods = cv2.resize(gaussian_filter(rng.normal(size=(200, 200)), 7), (n, n)) > -0.02
    yy, xx = np.mgrid[0:n, 0:n]
    town = (np.abs(xx - cx) < 560) & (np.abs(n - yy - cy) < 460)
    img[woods] = (200, 228, 178)
    img[town] = (246, 196, 194)
    t1 = from_origin(0, S, 1, 1)
    img[rasterize([g for g, _ in water], (n, n), transform=t1) > 0] = (178, 214, 236)

    def draw(line, color, w):
        p = np.array([(x, n - y) for x, y in line.coords], np.int32)
        cv2.polylines(img, [p], False, color, w, cv2.LINE_AA)
    zz = cv2.resize(z.astype(np.float32), (n, n))
    img[(np.abs((zz % 3) - 1.5) < 0.03)] = (176, 128, 92)
    for r in roads:
        draw(r, (30, 30, 30), 14)
        draw(r, (215, 70, 60), 9)
    for x, y, s in dots:
        box = cv2.boxPoints(((x, n - y), (s, s), float(rng.uniform(0, 90))))
        cv2.fillPoly(img, [box.astype(np.int32)], (35, 31, 32), cv2.LINE_AA)
    for k in range(6):
        cv2.putText(img, "TEST LAKE ROAD", (300 + 700 * k % (n - 900), 400 + 760 * k % (n - 400)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (35, 31, 32), 4, cv2.LINE_AA)
    img = np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    # The real map box crosses the 45.625 sheet line, so split into two sheets that
    # overlap a bit, like paper margins do.
    _, y_line = proj.lonlat_to_game(proj.cfg["map"]["center_lon"], 45.625)
    cut = int(np.clip(n - y_line, 200, n - 200))
    for name, r0, r1 in (("north", 0, cut + 60), ("south", cut - 60, n)):
        with rasterio.open(proj.raw / "topo" / f"fake_1982_{name}.tif", "w", driver="GTiff", width=n,
                           height=r1 - r0, count=3, dtype="uint8", crs=proj.crs,
                           transform=from_origin(proj.x0, proj.y0 + S - r0, 1, 1)) as d:
            d.write(img[r0:r1].transpose(2, 0, 1))
    return truth

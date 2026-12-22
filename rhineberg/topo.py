"""Pull 1982 information out of the scanned USGS topo: house squares, town tint, woods tint."""
from __future__ import annotations

import math

import cv2
import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import box, Polygon

from . import raster

QUAD = 0.125  # 7.5 minutes


def _sheet_mask(path, proj, n):
    """The mapped area of one sheet, without its paper margins.

    A 7.5' sheet covers one 0.125 degree cell, so find the cell its middle is in.
    """
    with rasterio.open(path) as src:
        cx, cy = src.xy(src.height / 2, src.width / 2)
        crs = src.crs
    # Old sheets are drawn on NAD27
    geo = "EPSG:4267"
    lon, lat = Transformer.from_crs(crs, geo, always_xy=True).transform(cx, cy)
    w, s = math.floor(lon / QUAD) * QUAD, math.floor(lat / QUAD) * QUAD
    ring = np.array(box(w, s, w + QUAD, s + QUAD).segmentize(QUAD / 20).exterior.coords)
    x, y = Transformer.from_crs(geo, proj.crs, always_xy=True).transform(ring[:, 0], ring[:, 1])
    # Pull in a hair to drop the neatline itself
    cell = Polygon(np.c_[np.asarray(x) - proj.x0, np.asarray(y) - proj.y0]).buffer(-6)
    return raster.burn([cell], proj, n).astype(bool)


def load(proj):
    """Mosaic the sheets. Returns (rgb, covered) or None if there are none."""
    files = sorted(p for p in (proj.raw / "topo").iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    if not files:
        return None
    n = round(proj.size / proj.cfg["topo"]["res_m"])
    rgb = np.full((n, n, 3), 255, np.uint8)
    covered = np.zeros((n, n), bool)
    for p in files:
        img, valid = raster.warp_rgb(p, proj, n)
        use = valid & _sheet_mask(p, proj, n) & ~covered
        rgb[use] = img[use]
        covered |= use
    c = proj.cfg["topo"]
    if c["shift_e_m"] or c["shift_n_m"]:
        res = proj.size / n
        m = np.float32([[1, 0, c["shift_e_m"] / res], [0, 1, -c["shift_n_m"] / res]])
        rgb = cv2.warpAffine(rgb, m, (n, n), borderValue=(255, 255, 255))
        covered = cv2.warpAffine(covered.astype(np.uint8), m, (n, n)).astype(bool)
    return rgb, covered


def _fraction(mask, win):
    """Share of nearby pixels in mask. Evens out printed halftone dots."""
    win = max(3, int(win) | 1)
    return cv2.blur(mask.astype(np.float32), (win, win))


def analyze(rgb, covered, proj):
    c = proj.cfg["topo"]
    res = proj.size / rgb.shape[0]
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    black = (np.maximum(np.maximum(r, g), b) < c["black_max"]) & covered

    # Opening wipes out road lines and most lettering, solid squares survive
    k = max(3, round(c["dot_min_m"] / res))
    solid = cv2.morphologyEx(black.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    count, labels, stats, cent = cv2.connectedComponentsWithStats(solid, connectivity=4)
    dots = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        # Measure in the rotated frame, since squares are often drawn at an angle
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == i)
        (_, (rw, rh), _) = cv2.minAreaRect(np.c_[xs, ys].astype(np.float32))
        rw, rh = (rw + 1) * res, (rh + 1) * res
        if max(rw, rh) > c["dot_max_m"] or min(rw, rh) < c["dot_min_m"] * 0.8:
            continue
        if max(rw, rh) / min(rw, rh) > 3 or area * res ** 2 / (rw * rh) < c["dot_min_fill"]:
            continue
        dots.append(((cent[i][0] + 0.5) * res, proj.size - (cent[i][1] + 0.5) * res))

    win = 60 / res
    ink = _fraction(~black & covered, win) + 1e-6
    pink = (r > g + 18) & (r > b + 8) & (r > 170) & covered      # urban tint, not brown contours
    green = (g > r + 12) & (g > b + 8) & covered
    town = _fraction(pink, win) / ink > c["town_fraction"]
    woods = _fraction(green, win) / ink > c["woods_fraction"]
    # Close the hairline gap where two sheets meet, or it shows up as a treeless strip
    k = round(30 / res) | 1
    pad = cv2.copyMakeBorder(covered.astype(np.uint8), k, k, k, k, cv2.BORDER_REPLICATE)
    covered = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))[k:-k, k:-k].astype(bool)
    return dict(dots=np.array(dots, float).reshape(-1, 2), town=town, woods=woods, covered=covered)


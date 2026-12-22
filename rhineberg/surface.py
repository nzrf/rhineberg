"""Ground cover: surface mask, satellite texture, and where the woods are."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from rasterio.enums import Resampling

from . import osm, raster

# name: (mask color, ground color for the synthetic satellite). The mask colors
# must match layers.cfg exactly, so both are generated from this table.
SURFACES = {
    "cp_gravel": ((127, 127, 127), (128, 121, 110)),
    "cp_conifer_common1": ((0, 255, 255), (58, 62, 40)),
    "cp_grass": ((172, 211, 115), (104, 106, 62)),
    "cp_grass_tall": ((255, 240, 76), (128, 119, 70)),
    "cp_dirt": ((160, 90, 40), (112, 92, 68)),
    "cp_concrete1": ((255, 0, 255), (92, 92, 92)),
}
NAMES = list(SURFACES)
GRAVEL, WOODS, GRASS, TALL, DIRT, PAVED = range(6)
PAVED_KINDS = {"trunk", "primary", "secondary", "tertiary", "residential"}
NLCD_WOODS = {41: 1, 42: 2, 43: 3, 90: 4}    # to hardwood, conifer, mixed, swamp
WOOD_TYPES = ["", "hardwood", "conifer", "mixed", "swamp"]


def _up(mask, n):
    return cv2.resize(mask.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST).astype(bool)


def noise(n, scale_px, seed):
    """Smooth 0..1 noise at a given blob size."""
    k = max(4, int(n / scale_px))
    small = np.random.default_rng(seed).random((k, k), dtype=np.float32)
    return np.clip(cv2.resize(small, (n, n), interpolation=cv2.INTER_CUBIC), 0, 1)


def ground(proj, feats, info):
    """Work out woods, wood type, water and the surface class of every pixel."""
    n = proj.px
    water = raster.burn([f.geom for f in osm.water_areas(feats)], proj, n).astype(bool)
    lc_files = sorted(p for p in (proj.raw / "landcover").iterdir() if p.suffix.lower() in (".tif", ".tiff"))
    lc = None
    if lc_files:
        lc = np.nan_to_num(raster.warp_files(lc_files, proj, n, Resampling.nearest)).astype(np.uint8)

    osm_woods = [f.geom for f in feats if f.geom.area > 0 and
                 (f.tags.get("natural") == "wood" or f.tags.get("landuse") == "forest")]
    woods = raster.burn(osm_woods, proj, n).astype(bool)
    source = "OSM"
    if lc is not None:
        woods = np.isin(lc, list(NLCD_WOODS))
        source = "land cover"
    # The green on the 1982 sheets beats both, where the sheet has any
    if info is not None and info["woods"].mean() > 0.02:
        woods = np.where(_up(info["covered"], n), _up(info["woods"], n), woods)
        source = "1982 topo" + ("" if info["covered"].all() else f", then {source}")
    print(f"  woods from {source}: {100 * woods.mean():.0f}% of the map")

    cls = np.full((n, n), GRASS, np.uint8)
    open_land = [f.geom for f in feats if f.geom.area > 0 and
                 (f.tags.get("landuse") in ("farmland", "meadow") or
                  f.tags.get("natural") in ("wetland", "grassland", "scrub", "heath"))]
    cls[raster.burn(open_land, proj, n) > 0] = TALL
    if lc is not None:
        cls[np.isin(lc, (52, 71, 81, 82, 95))] = TALL
    cls[woods] = WOODS

    kind = np.zeros((n, n), np.uint8)
    # No type data: let noise decide, so stands look like stands
    v = noise(n, 350 / proj.res, proj.cfg["seed"])
    kind[woods] = np.where(v < 0.38, 2, np.where(v < 0.62, 3, 1))[woods]
    if lc is not None:
        for code, t in NLCD_WOODS.items():
            kind[woods & (lc == code)] = t
    swamp = raster.burn([f.geom for f in feats if f.tags.get("natural") == "wetland"
                         and f.geom.area > 0], proj, n) > 0
    kind[woods & swamp] = 4

    roads = osm.roads(feats, proj.cfg["roads"])
    order = {k: i for i, k in enumerate(proj.cfg["roads"]["width_m"])}
    roads.sort(key=lambda r: -order[r[1]])   # paint big roads last
    shoulder = raster.burn([f.geom.buffer(w / 2 + 1.5) for f, k, w in roads if k in PAVED_KINDS], proj, n) > 0
    surf = raster.burn([(f.geom.buffer(w / 2, cap_style="round"),
                         1 + (PAVED if k in PAVED_KINDS else DIRT if k == "track" else GRAVEL))
                        for f, k, w in roads], proj, n, touched=True)
    cls[shoulder] = GRAVEL
    cls[surf > 0] = (surf[surf > 0] - 1).astype(np.uint8)
    rail = raster.burn([f.geom.buffer(2.5) for f in feats if f.tags.get("railway") == "rail"], proj, n) > 0
    cls[rail] = GRAVEL
    road_px = (surf > 0) | shoulder | rail
    # Water wins except where a road bridges it. Bed is gravel with a dirt rim.
    bed = water & ~road_px
    cls[bed] = GRAVEL
    rim = cv2.dilate(water.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~water & ~road_px
    cls[rim] = DIRT
    woods &= ~water & ~road_px
    return dict(cls=cls, water=water, woods=woods, kind=kind, roads=roads, road_px=road_px)


def write_mask(proj, cls):
    lut = np.array([SURFACES[k][0] for k in NAMES], np.uint8)
    raster.save_rgb_tif(proj.build / "mask_lco.tif", lut[cls])
    c = proj.cfg["surface"]
    t, over = c["tile_px"] - 16, 0
    for r in range(0, proj.px, t):
        for q in range(0, proj.px, t):
            over += len(np.unique(cls[r:r + c["tile_px"], q:q + c["tile_px"]])) > c["max_per_tile"]
    if over:
        print(f"  NOTE: {over} tiles use more than {c['max_per_tile']} surfaces. "
              "If Terrain Builder complains or textures look wrong there, simplify the mask.")


def write_satellite(proj, g):
    n = proj.px
    if proj.cfg["surface"]["mode"] == "naip":
        files = sorted((proj.raw / "naip").glob("*.tif"))
        if not files:
            raise SystemExit("surface.mode is naip but data/raw/naip is empty. Run: rhineberg fetch naip")
        sat = np.zeros((n, n, 3), np.uint8)
        for p in files:
            img, valid = raster.warp_rgb(p, proj, n)
            sat[valid] = img[valid]
    else:
        lut = np.array([SURFACES[k][1] for k in NAMES], np.uint8)
        sat = lut[g["cls"]]
        # Break up flat color: canopy mottling, big soft patches, fine grain
        seed = proj.cfg["seed"]
        fine, mid, big = (noise(n, s / proj.res, seed + i) for i, s in enumerate((4, 25, 220)))
        gain = 0.72 + 0.28 * fine + 0.14 * mid + 0.16 * big
        gain[g["woods"]] *= 0.80 + 0.35 * fine[g["woods"]]
        gain[g["road_px"]] = 0.95 + 0.1 * mid[g["road_px"]]
        sat[g["water"] & ~g["road_px"]] = (44, 52, 50)
        for i in range(3):
            sat[..., i] = np.clip(sat[..., i] * gain, 0, 255).astype(np.uint8)
    raster.save_rgb_tif(proj.build / "sat_lco.tif", sat)
    small = cv2.resize(sat, (1600, 1600), interpolation=cv2.INTER_AREA)
    Image.fromarray(small).save(proj.build / "sat_preview.png")

"""Read an Overpass `out geom` JSON file into shapes in game coordinates."""
from __future__ import annotations

import json
from dataclasses import dataclass

from shapely import make_valid
from shapely.geometry import LineString, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union


@dataclass
class Feature:
    id: str
    tags: dict
    geom: object


def _pts(geometry, proj):
    pts = [p for p in geometry if p]
    if not pts:
        return []
    x, y = proj.lonlat_to_game([p["lon"] for p in pts], [p["lat"] for p in pts])
    return list(zip(x.tolist(), y.tolist()))


def _relation_area(members, proj):
    def rings(want):
        lines = []
        for m in members:
            inner = m.get("role") == "inner"
            if m.get("type") == "way" and m.get("geometry") and inner == want:
                p = _pts(m["geometry"], proj)
                if len(p) > 1:
                    lines.append(LineString(p))
        if not lines:
            return None
        merged = linemerge(lines) if len(lines) > 1 else lines[0]
        return unary_union(list(polygonize(merged)))
    outer, inner = rings(False), rings(True)
    if outer is None or outer.is_empty:
        return None
    return outer.difference(inner) if inner is not None else outer


def is_area(tags):
    if any(k in tags for k in ("building", "landuse", "natural", "leisure", "amenity")):
        return True
    return "water" in tags or tags.get("area") == "yes" or tags.get("waterway") == "riverbank"


def load(path, proj, margin=200.0) -> list[Feature]:
    data = json.loads(path.read_text())
    if data.get("remark") and "error" in data["remark"]:
        raise ValueError(f"Overpass returned a partial result: {data['remark']}")
    clip = box(-margin, -margin, proj.size + margin, proj.size + margin)
    out = []
    for el in data["elements"]:
        tags = el.get("tags") or {}
        geom = None
        if el["type"] == "way" and el.get("geometry"):
            p = _pts(el["geometry"], proj)
            closed = len(p) >= 4 and p[0] == p[-1]
            if closed and is_area(tags) and "highway" not in tags:
                geom = Polygon(p)
            elif len(p) >= 2:
                geom = LineString(p)
        elif el["type"] == "relation":
            geom = _relation_area(el.get("members", []), proj)
        if geom is None or not geom.intersects(clip):
            continue
        if not geom.is_valid:
            geom = make_valid(geom)
        # Keep buildings whole, trim everything else
        if "building" not in tags:
            geom = geom.intersection(clip)
        if not geom.is_empty:
            out.append(Feature(f"{el['type'][0]}{el['id']}", tags, geom))
    return out


def water_areas(feats):
    return [f for f in feats if f.geom.area > 0 and
            (f.tags.get("natural") == "water" or f.tags.get("waterway") == "riverbank"
             or f.tags.get("landuse") == "reservoir")]


def roads(feats, cfg):
    skip = {str(i) for i in cfg["drop_ids"]}
    refs = set(cfg["drop_refs"])
    out = []
    for f in feats:
        kind = f.tags.get("highway", "").replace("_link", "")
        kind = "trunk" if kind == "motorway" else kind
        if kind not in cfg["width_m"] or f.geom.length == 0 or f.geom.area > 0:
            continue
        if kind == "service" and f.tags.get("service") in ("parking_aisle", "drive-through"):
            continue
        if f.id[1:] in skip or f.tags.get("ref") in refs:
            continue
        out.append((f, kind, cfg["width_m"][kind]))
    return out

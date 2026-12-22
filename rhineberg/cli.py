"""Command line: rhineberg fetch | build | demo"""
from __future__ import annotations

import argparse

from . import buildings, fetch, mod, objects, osm, surface, terrain, topo
from .grid import Project


def build(proj, only_terrain=False):
    src = proj.raw / "osm.json"
    if not src.exists():
        raise SystemExit("No data/raw/osm.json yet. Run: rhineberg fetch")
    print(f"{proj.name}: {proj.size / 1000:.2f} km, {proj.grid} grid, {proj.res:.2f} m/px")
    feats = osm.load(src, proj)
    print("terrain")
    heights = terrain.run(proj, feats)
    if only_terrain:
        return
    print("1982 map")
    sheets = topo.load(proj)
    img, info = (sheets[0], topo.analyze(*sheets, proj)) if sheets else (None, None)
    print("ground")
    g = surface.ground(proj, feats, info)
    surface.write_mask(proj, g["cls"])
    surface.write_satellite(proj, g)
    print("buildings")
    blds = buildings.run(proj, feats, img, info, g["water"])
    models = objects.load_models(proj)
    objects.write_buildings(proj, blds, models)
    print("trees and roads")
    objects.write_trees(proj, g, blds, models)
    objects.write_road_guides(proj, g["roads"])
    print("mod files")
    mod.run(proj, heights, g)
    print(f"Done. Look at {proj.build / 'buildings_1982.png'} first.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rhineberg")
    ap.add_argument("-c", "--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download source data")
    f.add_argument("what", nargs="*", choices=["osm", "dem", "topo", "naip"], default=[])
    sub.add_parser("terrain", help="heightmap and water report only")
    sub.add_parser("build", help="everything")
    sub.add_parser("demo", help="build a made-up town, no downloads needed")
    a = ap.parse_args(argv)
    if a.cmd == "demo":
        from . import synth
        proj = Project.load(a.config)
        root = proj.root / "demo"
        proj = Project(proj.cfg, proj.root, root / "raw", root / "build")
        synth.make(proj)
        build(proj)
        return
    proj = Project.load(a.config)
    if a.cmd == "fetch":
        fetch.run(proj, a.what)
    else:
        build(proj, only_terrain=a.cmd == "terrain")

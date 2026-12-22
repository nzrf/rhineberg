import csv
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from shapely.geometry import box

from rhineberg import buildings, cli, fetch, osm, synth, terrain
from rhineberg.grid import Project
from rhineberg.surface import SURFACES

ROOT = Path(__file__).resolve().parents[1]


def make_project(tmp, **over):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    for sec, vals in over.items():
        cfg[sec].update(vals)
    return Project(cfg, ROOT, tmp / "raw", tmp / "build")


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    proj = make_project(tmp_path_factory.mktemp("demo"))
    truth = synth.make(proj)
    cli.build(proj)
    with open(proj.build / "buildings.csv") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    return proj, truth, rows


def test_coordinates_round_trip():
    import tempfile
    p = make_project(Path(tempfile.mkdtemp()))
    x, y = p.lonlat_to_game(p.cfg["map"]["center_lon"], p.cfg["map"]["center_lat"])
    assert abs(x - p.size / 2) < 1 and abs(y - p.size / 2) < 1
    lon, lat = p.game_to_lonlat(x, y)
    assert lon == pytest.approx(-89.4121) and lat == pytest.approx(45.6366)


def test_old_kept_new_dropped(built):
    _, truth, rows = built
    kept = lambda ids: np.mean([rows[i]["kept"] == "1" for i in ids])
    assert kept(truth["old"]) >= 0.95
    assert kept(truth["new"]) <= 0.05
    assert kept(truth["town"]) == 1
    assert kept(truth["shed"]) >= 0.95
    assert rows[truth["mill"]]["kept"] == "1"


def test_lost_squares_found(built):
    proj, truth, _ = built
    from rhineberg import topo
    dots = topo.analyze(*topo.load(proj), proj)["dots"]
    for p in truth["lost"]:
        assert np.hypot(*(dots - p).T).min() < 6


def test_heightmap(built):
    proj, _, _ = built
    lines = (proj.build / "terrain.asc").read_text().splitlines()
    head = dict(l.split() for l in lines[:6])
    assert head["ncols"] == head["nrows"] == "1024"
    assert float(head["xllcorner"]) == 200000 and float(head["cellsize"]) == 5
    z = np.array([l.split() for l in lines[6:]], float)
    assert z.shape == (1024, 1024)
    S = proj.size
    at = lambda x, y: z[int((S - y) / 5), int(x / 5)]
    assert at(0.45 * S, 0.2 * S) < 0            # river is under sea level
    assert -2 < at(0.5 * S, 0.8 * S) < 4.5      # lake bed sits under its own 4.5 m surface
    assert at(0.05 * S, 0.05 * S) >= 0.3        # land is dry


def test_seam_between_sheets_keeps_its_trees(built):
    proj, _, _ = built
    mask = cv2.imread(str(proj.build / "mask_lco.tif"))[..., ::-1]
    _, y = proj.lonlat_to_game(-89.4121, 45.625)
    r = int(proj.size - y)
    woods = np.all(mask == SURFACES["cp_conifer_common1"][0], axis=2)
    on, off = woods[r - 8:r + 8].mean(), woods[r + 60:r + 90].mean()
    assert on > off * 0.8


def test_mask_only_uses_legend_colors(built):
    proj, _, _ = built
    mask = cv2.imread(str(proj.build / "mask_lco.tif"))[..., ::-1]
    assert mask.shape == (5120, 5120, 3)
    colors = {tuple(int(v) for v in c) for c in np.unique(mask.reshape(-1, 3), axis=0)}
    assert colors <= {c for c, _ in SURFACES.values()}
    cfg = (proj.build / "mod/rhineberg/source/layers.cfg").read_text()
    assert set(re.findall(r"\{\{(\d+,\d+,\d+)\}\}", cfg)) == {",".join(map(str, c)) for c, _ in SURFACES.values()}


def test_object_files(built):
    proj, _, rows = built
    pat = re.compile(r'^"[\w]+";(\d+\.\d+);(\d+\.\d+);\d+\.\d+;0\.00;0\.00;\d\.\d+;0\.000;$')
    files = [proj.build / "objects_buildings.txt", *sorted(proj.build.glob("objects_trees_*.txt"))]
    assert len(files) > 1
    for f in files:
        for line in f.read_text().splitlines():
            m = pat.match(line)
            assert m, line
            assert 200000 <= float(m[1]) <= 205120 and 0 <= float(m[2]) <= 5120


def test_no_trees_in_water_or_houses(built):
    from scipy.spatial import cKDTree
    proj, _, rows = built
    pts = []
    for f in proj.build.glob("objects_trees_*.txt"):
        pts += [[float(v) for v in l.split(";")[1:3]] for l in f.read_text().splitlines()]
    pts = np.array(pts) - (200000, 0)
    S = proj.size
    assert np.hypot(*(pts - (0.5 * S, 0.74 * S)).T).min() > 0.13 * S - 60
    homes = [(float(r["game_x"]), float(r["game_y"])) for r in rows.values() if r["kept"] == "1"]
    assert cKDTree(pts).query(homes)[0].min() > 9


def test_braces_balance(built):
    proj, _, _ = built
    for f in (proj.build / "mod").rglob("*.c*"):
        t = f.read_text()
        assert t.count("{") == t.count("}") > 0, f


def _b(i, x, area=100):
    w = area / 10
    return buildings.Building(i, x, 100, 10, w, 0, area, {}, box(x - 5, 100 - w / 2, x + 5, 100 + w / 2))


def _info(dots):
    on = np.ones((100, 100), bool)
    return dict(dots=np.array(dots, float).reshape(-1, 2), covered=on, town=~on, woods=~on)


def test_one_square_vouches_for_one_building(tmp_path):
    p = make_project(tmp_path)
    blds = [_b("a", 100), _b("b", 120), _b("c", 140)]
    buildings.classify(blds, _info([(101, 100)]), p, {})
    assert [b.kept for b in blds] == [True, False, False]


def test_overrides_win(tmp_path):
    p = make_project(tmp_path)
    blds = [_b("a", 100), _b("b", 300)]
    buildings.classify(blds, _info([(101, 100)]), p, {"a": "drop", "b": "keep"})
    assert [b.kept for b in blds] == [False, True]


def test_density_is_stable(tmp_path):
    dots = [(i * 50, 100) for i in range(1, 90)]
    def kept(d):
        blds = [_b(f"w{i}", i * 50) for i in range(1, 90)]
        buildings.classify(blds, _info(dots), make_project(tmp_path, buildings=dict(rural_density=d)), {})
        return {b.id for b in blds if b.kept}
    assert kept(0.4) < kept(0.7) < kept(1.0)
    assert len(kept(1.0)) == 89


def test_no_topo_keeps_everything_as_unknown(tmp_path):
    blds = [_b("a", 100)]
    buildings.classify(blds, None, make_project(tmp_path), {})
    assert blds[0].status == "unknown" and blds[0].kept


def test_sea_level_choice():
    cfg = dict(sea_level_m="auto", sea_min_area_ha=5)
    bodies = [dict(level=470.0, area_ha=30), dict(level=465.0, area_ha=0.2), dict(level=475.0, area_ha=99)]
    assert terrain.pick_sea_level(bodies, cfg) == 470
    assert terrain.pick_sea_level(bodies, dict(cfg, sea_level_m=472)) == 472
    assert terrain.pick_sea_level([], cfg) is None


def test_multipolygon_with_island(tmp_path):
    p = make_project(tmp_path)
    def ring(a, b):
        xs, ys = [a, b, b, a, a], [a, a, b, b, a]
        lon, lat = p.game_to_lonlat(xs, ys)
        return [dict(lat=float(q), lon=float(o)) for o, q in zip(lon, lat)]
    outer = ring(100, 500)
    members = [dict(type="way", role="outer", geometry=outer[:3]), dict(type="way", role="outer", geometry=outer[2:]),
               dict(type="way", role="inner", geometry=ring(200, 300))]
    assert osm._relation_area(members, p).area == pytest.approx(400 ** 2 - 100 ** 2, rel=1e-3)


def test_topo_fetch_picks_closest_year_per_sheet(tmp_path, monkeypatch):
    p = make_project(tmp_path)
    (p.raw / "topo").mkdir(parents=True)
    def item(name, year, minx, scale=24000):
        return dict(title=f"USGS 1:{scale}-scale Quadrangle for {name}, WI {year}", boundingBox=dict(minX=minx, minY=1),
                    urls=dict(GeoTIFF=f"https://x/{name}_{year}.tif"))
    items = [item("A", 1982, 1), item("A", 1977, 1), item("B", 1984, 2), item("C", 1940, 3), item("D", 1982, 4, 62500)]
    class R:
        raise_for_status = lambda s: None
        json = lambda s: dict(items=items)
    monkeypatch.setattr(fetch.requests, "get", lambda *a, **k: R())
    got = []
    monkeypatch.setattr(fetch, "_download", lambda url, dest, params=None: got.append(dest.name))
    fetch.topo(p)
    assert sorted(got) == ["A_1982.tif", "B_1984.tif"]

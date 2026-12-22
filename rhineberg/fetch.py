"""Download source data. Run this on a machine with normal internet access."""
from __future__ import annotations

import datetime as dt
import math
import re

import requests

UA = {"User-Agent": "rhineberg-terrain/0.1 (hobby map project)"}
DEM_URL = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
NAIP_URL = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
TNM_URL = "https://tnmaccess.nationalmap.gov/api/v1/products"
CHUNK = 2560


def _download(url, dest, params=None):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, params=params, headers=UA, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
    tmp.replace(dest)
    return dest


def _tiles(proj, folder, stem, url, extra, res=1.0):
    l, b, r, t = proj.bounds
    m = 20  # overlap so resampling has no seams
    n = math.ceil(proj.size / CHUNK)
    for i in range(n):
        for j in range(n):
            x0, y0 = l + i * CHUNK - m, b + j * CHUNK - m
            x1, y1 = min(l + (i + 1) * CHUNK, r) + m, min(b + (j + 1) * CHUNK, t) + m
            # The box is in the file name so moving the map never reuses old tiles
            dest = proj.raw / folder / f"{stem}_{x0:.0f}_{y0:.0f}_{x1:.0f}.tif"
            if dest.exists():
                continue
            wkid = proj.crs.split(":")[1]
            _download(url, dest, dict(
                bbox=f"{x0},{y0},{x1},{y1}", bboxSR=wkid, imageSR=wkid,
                size=f"{round((x1 - x0) / res)},{round((y1 - y0) / res)}",
                format="tiff", f="image", **extra))
            if dest.read_bytes()[:2] not in (b"II", b"MM"):
                msg = dest.read_text(errors="replace")[:300]
                dest.unlink()
                raise RuntimeError(f"server did not return a tif: {msg}")
            print("  got", dest.name)


def dem(proj):
    """1 m elevation from USGS 3DEP. The service serves its best data for the spot."""
    _tiles(proj, "dem", "3dep", DEM_URL,
           dict(pixelType="F32", interpolation="RSP_BilinearInterpolation"))


def naip(proj):
    """Modern aerials (USDA NAIP). Only needed for surface.mode: naip."""
    _tiles(proj, "naip", "naip", NAIP_URL,
           dict(pixelType="U8", bandIds="0,1,2", interpolation="RSP_BilinearInterpolation"))


def osm(proj):
    dest = proj.raw / "osm.json"
    w, s, e, n = proj.bounds_lonlat(margin_m=200)
    bb = f"{s},{w},{n},{e}"
    keys = ["building", "highway", "railway", "waterway", "natural", "landuse", "leisure"]
    body = "".join(f'way["{k}"]({bb});relation["{k}"]["type"="multipolygon"]({bb});' for k in keys)
    r = requests.post(OVERPASS_URL, data={"data": f"[out:json][timeout:180];({body});out body geom;"},
                      headers=UA, timeout=300)
    r.raise_for_status()
    dest.write_text(r.text)
    print("  got", dest.name)


def topo(proj):
    """Scanned USGS 1:24,000 sheets from around 1982 that touch the map."""
    w, s, e, n = proj.bounds_lonlat()
    r = requests.get(TNM_URL, headers=UA, timeout=120, params=dict(
        datasets="Historical Topographic Maps", bbox=f"{w},{s},{e},{n}", max=200, outputFormat="JSON"))
    r.raise_for_status()
    want, slack = proj.cfg["topo"]["year"], proj.cfg["topo"]["year_slack"]
    by_sheet, manual = {}, []
    for it in r.json().get("items", []):
        title = it.get("title", "")
        years = [int(y) for y in re.findall(r"\b(1[89]\d\d|20\d\d)\b", title)]
        if not years or "24000" not in title.replace(",", ""):
            continue
        off = min(abs(y - want) for y in years)
        if off > slack:
            continue
        links = [it.get("downloadURL") or ""] + list((it.get("urls") or {}).values())
        tif = next((u for u in links if u and u.lower().endswith((".tif", ".tiff"))), None)
        if not tif:
            manual.append(title)
            continue
        box = it.get("boundingBox") or {}
        key = (box.get("minX"), box.get("minY"))
        if key not in by_sheet or off < by_sheet[key][0]:
            by_sheet[key] = (off, title, tif)
    for _, title, url in by_sheet.values():
        dest = proj.raw / "topo" / url.rsplit("/", 1)[-1]
        if not dest.exists():
            _download(url, dest)
        print("  got", title)
    if manual or not by_sheet:
        print("  These need a manual download. Get the GeoTIFF version from")
        print("  https://ngmdb.usgs.gov/topoview/ and drop it in data/raw/topo/:")
        for t in manual or [f"1:24,000 sheets near {want} covering {s:.3f},{w:.3f} to {n:.3f},{e:.3f}"]:
            print("   -", t)


def run(proj, what):
    jobs = dict(osm=osm, dem=dem, topo=topo, naip=naip)
    names = what or ["osm", "dem", "topo"]
    failed = []
    for name in names:
        print(f"[{dt.datetime.now():%H:%M:%S}] {name}")
        try:
            jobs[name](proj)
        except (requests.RequestException, RuntimeError) as e:
            failed.append(name)
            print(f"  FAILED: {e}")
    if failed:
        raise SystemExit(f"Didn't get: {', '.join(failed)}. Rerun with: rhineberg fetch {' '.join(failed)}")

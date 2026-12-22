# Rhineberg

A DayZ terrain of Rhinelander, Wisconsin, thinned out to roughly how it looked in 1982.

This repo is the pipeline, not the map itself. Scripts turn public map data into files
you import into Terrain Builder. Source data and generated files stay out of git.

**Status:** the scripts work end to end on made-up test data. They have not been run on
the real Rhinelander data yet, and nothing has been loaded in DayZ yet.

## Quick start

Any OS with Python 3.10+. Windows is only needed later, for DayZ Tools.

```
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
rhineberg demo      # optional: fake town in demo/build, proves the install works
rhineberg fetch     # OpenStreetMap, USGS elevation, 1982 topo sheets
rhineberg build     # writes build/
```

Then open `build/buildings_1982.png`. Green and blue were there in 1982, red gets removed.

If `fetch` can't get the topo sheets, download the GeoTIFFs from
[topoView](https://ngmdb.usgs.gov/topoview/) into `data/raw/topo/`. The 5 km test box
crosses a sheet boundary at 45.625 N, so it needs **two** sheets: Rhinelander and the one south of it.

## What comes out

| File in `build/` | What it is |
| --- | --- |
| `buildings_1982.png` | Overlay for checking the house filter |
| `buildings.csv` | Every building, whether it was kept, and why |
| `water_bodies.csv` | Real and in-game level of each lake and river |
| `hand_place.csv` | Big buildings (the mill, schools) to place yourself |
| `terrain.asc` | Heightmap |
| `mask_lco.tif`, `sat_lco.tif` | Surface mask and satellite texture |
| `objects_*.txt` | Buildings and trees for import |
| `road_guides.shp` | Lines to follow with the Road Tool |
| `mod/` | `layers.cfg`, `config.cpp`, and a bare test mission |

## Changing things

- `config.yaml`: map center and size, sea level, house density, tree spacing, topo colors
- `models.yaml`: which DayZ model stands in for which kind of building
- `manual/overrides.csv`: force any single building to stay or go

Next steps: [docs/BUILD.md](docs/BUILD.md) for the Windows side, [docs/ROADMAP.md](docs/ROADMAP.md) for what's left.

## Data and credit

- Map data © OpenStreetMap contributors, ODbL. A released map has to credit them.
- Elevation, topo sheets and NAIP imagery: USGS and USDA, public domain.
- Don't commit anything extracted from DayZ or copied from Bohemia's samples. They're all rights reserved.

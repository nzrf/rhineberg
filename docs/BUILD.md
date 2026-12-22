# From build/ to walking around in DayZ

Windows, with DayZ and DayZ Tools installed. None of this has been tested with this map
yet, so expect to fix things. Bohemia's own guide is the reference:
[DayZ Terrain sample](https://community.bistudio.com/wiki/DayZ:Terrain_sample).

## 1. Get the sample working first

Follow that page until Bohemia's Utes sample opens in Terrain Builder. If the sample
doesn't work, this map won't either, and it's much easier to debug theirs.

## 2. Lay out the work drive

Copy `build/mod/rhineberg` to `P:\rhineberg`. Then put `terrain.asc`, `mask_lco.tif` and
`sat_lco.tif` in `P:\rhineberg\source`.

## 3. Terrain Builder project

New project, then a mapframe with:

| Setting | 5 km test |
| --- | --- |
| Easting, northing | 200000, 0 |
| Grid size | 1024 x 1024 |
| Cell size | 5 m |
| Terrain size | 5120 m |
| Satellite and mask source | 5120 x 5120 px, 1 m/px |
| Satellite and mask tiles | 512 x 512 px, 16 px overlap |
| Texture layer | pick from what it offers, near 40 m |

Point the layers config at `P:\rhineberg\source\layers.cfg` and the output at
`P:\rhineberg\world`.

## 4. Import

1. `terrain.asc` as terrain, then the satellite and mask images at 200000, 0.
2. Load the template libraries from the sample's `source\TemplateLibs`.
3. `objects_buildings.txt`, then each `objects_trees_*.txt`, each in its own layer.
   Use **relative** height. "Source template not found" means a library isn't loaded.
4. `road_guides.shp` as a reference to trace.

Save between imports.

## 5. Water

Sea level is the river, so the river just works. Everything marked `pond` in
`water_bodies.csv` has a dug-out bed but no water yet. Place pond models from the `water`
library at the listed `game_level_m`.

## 6. Export and run

Generate layers, export the WRP to `P:\rhineberg\world\rhineberg.wrp`, pack `world` and
`data` with Addon Builder, and load it as a local mod. Start with
`-mission=` pointed at `build/mod/mission/dayzOffline.rhineberg`.

There's no navmesh or loot yet, so no zombies and nothing to find. That's expected.

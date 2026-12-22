# Roadmap

## Milestone 1: walk around a 5 km Rhinelander
- [x] Pipeline: heightmap, water, 1982 filter, mask, satellite, objects, configs
- [ ] Run on real data and tune the topo color settings to the actual scan
- [ ] Pick the sea level from `water_bodies.csv`
- [ ] Check roads against 1982 and fill in `roads.drop_ids`
- [ ] Load it in DayZ

## Milestone 2: make it look right
- [ ] Lay real road pieces (they're only painted on the ground right now)
- [ ] Bridges
- [ ] Water in Boom Lake and the other lakes
- [ ] Place the mill and downtown by hand
- [ ] Fix model sizes and which way houses face
- [ ] Flatten ground under buildings

## Milestone 3: make it playable
- [ ] Navmesh, zombies, animals
- [ ] Loot, tuned so cabins, resorts and hunting shacks matter
- [ ] Vehicles and props that fit 1982

## Milestone 4: full 15 km
- [ ] Cut memory use. The full-size build ran out of memory on an 8 GB machine.
- [ ] `grid: 2048`, `cell_m: 7.5`, `image_px: 15360`

## Known limits
- The filter reads some bold map lettering as houses. That only matters if you turn on
  `buildings.restore_lost`, so check the orange rings on the overlay first.
- Inside the 1982 town tint, single houses weren't drawn, so all of today's are kept.
- Open-outline squares (barns, outbuildings) on the topo aren't detected.
- Lake depths are invented.

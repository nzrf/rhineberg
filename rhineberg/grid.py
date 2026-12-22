"""Config loading and the coordinate system.

Three coordinate spaces:
  projected  real-world meters in map.crs
  game       meters from the southwest corner of the map (what DayZ uses)
  TB         game, but with easting + 200000 (what Terrain Builder uses)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from pyproj import Transformer
from rasterio.transform import from_origin

TB_EASTING = 200000.0


class Project:
    def __init__(self, cfg: dict, root: Path, raw: Path | None = None, build: Path | None = None):
        self.cfg = cfg
        self.root = Path(root)
        self.raw = Path(raw or self.root / "data" / "raw")
        self.build = Path(build or self.root / "build")
        self.build.mkdir(parents=True, exist_ok=True)
        m = cfg["map"]
        self.name = m["name"]
        self.grid = int(m["grid"])
        self.cell = float(m["cell_m"])
        self.size = self.grid * self.cell
        self.px = int(m["image_px"])
        self.res = self.size / self.px
        self.crs = m["crs"]
        self._fwd = Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self._inv = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        cx, cy = self._fwd.transform(m["center_lon"], m["center_lat"])
        # Snap to whole meters so reruns line up exactly
        self.x0 = round(cx - self.size / 2)
        self.y0 = round(cy - self.size / 2)

    @classmethod
    def load(cls, path="config.yaml", **kw) -> "Project":
        path = Path(path)
        return cls(yaml.safe_load(path.read_text()), path.resolve().parent, **kw)

    @property
    def bounds(self):
        """Projected (left, bottom, right, top)."""
        return self.x0, self.y0, self.x0 + self.size, self.y0 + self.size

    def bounds_lonlat(self, margin_m=0.0):
        l, b, r, t = self.bounds
        return self._inv.transform_bounds(l - margin_m, b - margin_m, r + margin_m, t + margin_m)

    def transform(self, res: float):
        """Raster transform covering the map at `res` meters per pixel."""
        return from_origin(self.x0, self.y0 + self.size, res, res)

    def lonlat_to_game(self, lon, lat):
        x, y = self._fwd.transform(lon, lat)
        return np.asarray(x) - self.x0, np.asarray(y) - self.y0

    def game_to_lonlat(self, x, y):
        return self._inv.transform(np.asarray(x) + self.x0, np.asarray(y) + self.y0)

    def inside(self, x, y, margin=0.0):
        return margin <= x < self.size - margin and margin <= y < self.size - margin

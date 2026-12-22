"""Raster helpers: warp source files to the map, burn shapes into the map."""
from __future__ import annotations

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject


def warp_files(paths, proj, n: int, resampling=None) -> np.ndarray:
    """Mosaic single-band rasters onto an n x n grid over the map. Gaps are NaN."""
    res = proj.size / n
    out = np.full((n, n), np.nan, np.float32)
    for p in paths:
        with rasterio.open(p) as src:
            if src.crs is None:
                raise ValueError(f"{p} has no coordinate system in it")
            dst = np.full((n, n), np.nan, np.float32)
            how = resampling
            if how is None:
                how = Resampling.average if _src_res_m(src) < res * 0.75 else Resampling.bilinear
            reproject(rasterio.band(src, 1), dst, dst_transform=proj.transform(res),
                      dst_crs=proj.crs, dst_nodata=np.nan, resampling=how)
        out = np.where(np.isnan(out), dst, out)
    return out


def _src_res_m(src) -> float:
    r = abs(src.transform.a)
    if src.crs.is_geographic:
        return r * 111000
    return r * (src.crs.linear_units_factor[1] or 1.0)


def warp_rgb(path, proj, n: int):
    """Warp an RGB or paletted image. Returns (rgb uint8, valid mask)."""
    with rasterio.open(path) as src:
        if src.count >= 3:
            bands = src.read([1, 2, 3])
        else:
            idx = src.read(1)
            try:
                table = src.colormap(1)
                lut = np.zeros((256, 3), np.uint8)
                for k, v in table.items():
                    lut[k] = v[:3]
                bands = lut[idx].transpose(2, 0, 1)
            except ValueError:
                bands = np.repeat(idx[None], 3, 0)
        res = proj.size / n
        kw = dict(src_transform=src.transform, src_crs=src.crs,
                  dst_transform=proj.transform(res), dst_crs=proj.crs)
        how = Resampling.average if _src_res_m(src) < res * 0.75 else Resampling.bilinear
        out = np.zeros((3, n, n), np.uint8)
        reproject(bands, out, resampling=how, **kw)
        valid = np.zeros((n, n), np.uint8)
        reproject(np.ones(bands.shape[1:], np.uint8), valid,
                  resampling=Resampling.nearest, **kw)
    return out.transpose(1, 2, 0), valid.astype(bool)


def burn(shapes, proj, n: int, value=1, touched=False) -> np.ndarray:
    """Burn shapes given in game coordinates onto an n x n uint8 grid, north up.

    shapes: geometries, or (geometry, value) pairs.
    """
    items = [s if isinstance(s, tuple) else (s, value) for s in shapes]
    items = [(g, v) for g, v in items if not g.is_empty]
    if not items:
        return np.zeros((n, n), np.int32)
    res = proj.size / n
    return rasterize(items, out_shape=(n, n), transform=from_origin(0, proj.size, res, res),
                     fill=0, all_touched=touched, dtype="int32")


def sample(arr: np.ndarray, proj, x, y):
    """Nearest value of a north-up map raster at game coordinates."""
    n = arr.shape[0]
    res = proj.size / n
    c = np.clip((np.asarray(x) / res).astype(int), 0, n - 1)
    r = np.clip(((proj.size - np.asarray(y)) / res).astype(int), 0, n - 1)
    return arr[r, c]


def save_rgb_tif(path, rgb):
    """Uncompressed RGB tif, same flavor as Bohemia's sample terrain uses."""
    if not cv2.imwrite(str(path), rgb[..., ::-1], [cv2.IMWRITE_TIFF_COMPRESSION, 1]):
        raise OSError(f"could not write {path}")

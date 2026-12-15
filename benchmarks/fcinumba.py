"""
fcinumba  —  numba port of the Rust `fcirgb` engine (render.rs, geos.rs, mercator.rs, recipes.rs)
─────────────────────────────────────────────────────────────────────────────────────────────────
Same algorithm as Rust: for every Web-Mercator output pixel, inverse-project to the geostationary
scan angles, sample each channel grid (nearest / bilinear), apply the (min, max, gamma) stretch.
One fused, parallel (prange) pass; off-disk / missing pixels are transparent.

Warm-up / JIT policy
  • kernels have EXPLICIT signatures  → compiled once at import, never re-specialised at run time
  • cache=True + NUMBA_CACHE_DIR (default ./.numba_cache next to this file)
        first ever run  : compile ≈ 5-15 s  (printed as "compiled")
        later runs      : load from disk ≈ 0.2-0.6 s  (printed as "cache hit")
  • warmup() runs the kernel once on a tiny dummy problem so thread-pool start-up and first-call
    overhead are paid before the first real slot and show up separately in the timings.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

# must be set BEFORE numba is imported
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent / ".numba_cache"))

import numpy as np
import numba
from numba import njit, prange, types

from fcinumba_io import GeosParams, Grid, SlotData, load_slot

# ══════════════════════════════════════════════════════════════════════════════
#  RECIPES  (recipes.rs — name, ((chA, chB|None, min, max, gamma) x3), daytime_only)
# ══════════════════════════════════════════════════════════════════════════════
_R = {
    "dust": (("ir_123", "ir_105", -7.1, 2.4, 1.0), ("ir_105", "ir_87", 0.2, 12.7, 2.5), ("ir_105", None, 260.9, 289.0, 1.0)),
    "ash": (("ir_123", "ir_105", -7.1, 2.4, 1.0), ("ir_105", "ir_87", -3.2, 4.4, 1.0), ("ir_105", None, 242.8, 303.1, 1.0)),
    "fog": (("ir_123", "ir_105", -4.0, 2.0, 1.0), ("ir_105", "ir_87", 0.0, 6.0, 1.0), ("ir_105", None, 243.0, 283.0, 1.0)),
    "night_microphysics": (("ir_123", "ir_105", -4.0, 2.0, 1.0), ("ir_105", "ir_87", -4.0, 6.0, 1.0), ("ir_105", None, 243.0, 293.0, 1.0)),
    "24h_microphysics": (("ir_123", "ir_105", -7.1, 2.4, 1.0), ("ir_105", "ir_87", 0.2, 5.2, 1.2), ("ir_105", None, 247.8, 303.1, 1.0)),
    "airmass": (("wv_63", "wv_73", -23.8, 1.4, 1.0), ("ir_97", "ir_105", -39.7, 4.1, 1.0), ("wv_63", None, 244.5, 209.4, 1.0)),
    "overshooting_tops": (("wv_63", "ir_105", -23.8, 6.4, 1.0), ("ir_97", "ir_105", -29.9, 23.6, 1.0), ("wv_63", None, 244.5, 191.4, 1.0)),
    "natural_color": (("nir_16", None, 0.0, 100.0, 1.0), ("vis_08", None, 0.0, 100.0, 1.0), ("vis_06", None, 0.0, 100.0, 1.0)),
    "cloud_phase": (("nir_16", None, 0.0, 50.0, 1.0), ("nir_22", None, 0.0, 50.0, 1.0), ("vis_06", None, 0.0, 100.0, 1.0)),
    "day_microphysics": (("vis_08", None, 0.0, 100.0, 1.0), ("nir_16", None, 0.0, 60.0, 2.5), ("ir_105", None, 203.0, 323.0, 1.0)),
    "cloud_type": (("nir_13", None, 0.0, 10.0, 1.5), ("vis_06", None, 0.0, 80.0, 0.75), ("nir_16", None, 0.0, 80.0, 1.0)),
    "fire_temperature": (("ir_38", None, 273.0, 333.0, 0.4), ("nir_22", None, 0.0, 100.0, 1.0), ("nir_16", None, 0.0, 75.0, 1.0)),
}


def find_recipe(name: str) -> Optional[str]:
    n = name.lower().replace("-", "_")
    return n if n in _R else None


def supported_composites() -> set:
    return set(_R)


def recipe_channels(name: str) -> List[str]:
    out: List[str] = []
    for a, b, *_ in _R[name]:
        for c in (a, b):
            if c and c not in out:
                out.append(c)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  MERCATOR OUTPUT GRID  (mercator.rs)
# ══════════════════════════════════════════════════════════════════════════════
R_EARTH = 6_378_137.0
MAX_LAT = 85.051_128_78


def _lat_to_y(lat):  return R_EARTH * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
def _x_to_lon(x):    return math.degrees(x / R_EARTH)
def _y_to_lat(y):    return math.degrees(2 * math.atan(math.exp(y / R_EARTH)) - math.pi / 2)


class OutGrid:
    def __init__(self, bbox: Sequence[float], res_m: float):
        w, s, e, n = bbox
        if not (w < e and s < n):
            raise ValueError(f"bbox must satisfy west < east and south < north, got {list(bbox)}")
        if s < -MAX_LAT or n > MAX_LAT:
            raise ValueError(f"latitudes must be within ±{MAX_LAT:.2f} for Web-Mercator, got {s}..{n}")
        if not (math.isfinite(res_m) and res_m > 0):
            raise ValueError("resolution must be > 0")
        self.x_min = R_EARTH * math.radians(w)
        self.y_max = _lat_to_y(n)
        self.res = res_m
        self.width = max(1, int(math.floor((R_EARTH * math.radians(e) - self.x_min) / res_m + 0.5)))
        self.height = max(1, int(math.floor((self.y_max - _lat_to_y(s)) / res_m + 0.5)))

    def lons(self) -> np.ndarray:
        return np.degrees((self.x_min + (np.arange(self.width) + 0.5) * self.res) / R_EARTH)

    def lats(self) -> np.ndarray:
        y = self.y_max - (np.arange(self.height) + 0.5) * self.res
        return np.degrees(2.0 * np.arctan(np.exp(y / R_EARTH)) - math.pi / 2)

    def bounds(self) -> List[float]:
        return [_x_to_lon(self.x_min),
                _y_to_lat(self.y_max - self.height * self.res),
                _x_to_lon(self.x_min + self.width * self.res),
                _y_to_lat(self.y_max)]


# ══════════════════════════════════════════════════════════════════════════════
#  KERNELS
# ══════════════════════════════════════════════════════════════════════════════
@njit(cache=True, nogil=True)
def _nearest(g, x0, dx, y0, dy, x, y):
    c = math.floor((x - x0) / dx + 0.5)
    r = math.floor((y - y0) / dy + 0.5)
    if c < 0.0 or r < 0.0 or c >= g.shape[1] or r >= g.shape[0]:
        return np.float32(np.nan)
    return g[int(r), int(c)]


@njit(cache=True, nogil=True)
def _bilinear(g, x0, dx, y0, dy, x, y):
    nr, nc = g.shape
    fc = (x - x0) / dx
    fr = (y - y0) / dy
    if fc < -0.5 or fr < -0.5 or fc > nc - 0.5 or fr > nr - 0.5:
        return np.float32(np.nan)
    c0 = math.floor(fc)
    r0 = math.floor(fr)
    tx = fc - c0
    ty = fr - r0
    acc = 0.0
    wsum = 0.0
    for k in range(2):
        r = int(r0) + k
        if r < 0 or r >= nr:
            continue
        wr = ty if k == 1 else 1.0 - ty
        for m in range(2):
            c = int(c0) + m
            if c < 0 or c >= nc:
                continue
            wc = tx if m == 1 else 1.0 - tx
            v = g[r, c]
            w = wr * wc
            if np.isfinite(v) and w > 0.0:
                acc += np.float64(v) * w
                wsum += w
    if wsum > 0.0:
        return np.float32(acc / wsum)
    return np.float32(np.nan)


@njit(cache=True, nogil=True)
def _px(ga, gb, geo, comp, k, mode, x, y):
    """One RGB component at scan angles (x, y). Returns 0..255, or -1 when the pixel is missing."""
    if mode == 0:
        v = _nearest(ga, geo[2 * k, 0], geo[2 * k, 1], geo[2 * k, 2], geo[2 * k, 3], x, y)
    else:
        v = _bilinear(ga, geo[2 * k, 0], geo[2 * k, 1], geo[2 * k, 2], geo[2 * k, 3], x, y)
    if comp[k, 3] > 0.5:
        if mode == 0:
            v2 = _nearest(gb, geo[2 * k + 1, 0], geo[2 * k + 1, 1], geo[2 * k + 1, 2], geo[2 * k + 1, 3], x, y)
        else:
            v2 = _bilinear(gb, geo[2 * k + 1, 0], geo[2 * k + 1, 1], geo[2 * k + 1, 2], geo[2 * k + 1, 3], x, y)
        v = v - v2
    if not np.isfinite(v):
        return -1
    mn = np.float32(comp[k, 0])
    mx = np.float32(comp[k, 1])
    ig = np.float32(comp[k, 2])
    t = (v - mn) / (mx - mn)
    if t < np.float32(0.0):
        t = np.float32(0.0)
    elif t > np.float32(1.0):
        t = np.float32(1.0)
    if ig != np.float32(1.0):
        t = t ** ig
    return int(t * np.float32(255.0) + np.float32(0.5))


_F32_2D = types.float32[:, ::1]
_F64_1D = types.float64[::1]
_F64_2D = types.float64[:, ::1]
_SIG = types.void(types.uint8[:, :, ::1], _F64_1D, _F64_1D, _F64_1D, _F64_1D,
                  _F32_2D, _F32_2D, _F32_2D, _F32_2D, _F32_2D, _F32_2D,
                  _F64_2D, _F64_2D, types.int64)


@njit(_SIG, cache=True, parallel=True, nogil=True)
def render_kernel(out, lats, col_s, col_c, gp, g0a, g0b, g1a, g1b, g2a, g2b, geo, comp, mode):
    """out[h,w,4] RGBA; lats[h] deg; col_s/col_c[w] = sin/cos(lon-lon0); gp = [sat_radius, a, b]."""
    h = out.shape[0]
    w = out.shape[1]
    hs = gp[0]
    a = gp[1]
    b = gp[2]
    ba2 = (b * b) / (a * a)
    e2 = 1.0 - ba2
    for j in prange(h):
        phi = math.radians(lats[j])
        phic = math.atan(ba2 * math.tan(phi))
        sphi = math.sin(phic)
        cphi = math.cos(phic)
        rl = b / math.sqrt(1.0 - e2 * cphi * cphi)
        a_cos = rl * cphi
        b_sin = rl * sphi
        for i in range(w):
            s = col_s[i]
            c = col_c[i]
            r1 = hs - a_cos * c
            r2 = -a_cos * s
            r3 = -b_sin
            if r1 * cphi * c + r2 * cphi * s + r3 * sphi <= 0.0:      # not visible from the satellite
                continue
            rn = math.sqrt(r1 * r1 + r2 * r2 + r3 * r3)
            x = math.atan2(-r2, r1)
            y = math.asin(-r3 / rn)
            v0 = _px(g0a, g0b, geo, comp, 0, mode, x, y)
            if v0 < 0:
                continue
            v1 = _px(g1a, g1b, geo, comp, 1, mode, x, y)
            if v1 < 0:
                continue
            v2 = _px(g2a, g2b, geo, comp, 2, mode, x, y)
            if v2 < 0:
                continue
            out[j, i, 0] = v0
            out[j, i, 1] = v1
            out[j, i, 2] = v2
            out[j, i, 3] = 255


# ══════════════════════════════════════════════════════════════════════════════
#  PYTHON WRAPPERS
# ══════════════════════════════════════════════════════════════════════════════
_DUMMY = np.zeros((1, 1), dtype=np.float32)


def set_threads(n: int) -> int:
    n = max(1, min(int(n), numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n)
    return n


def render_rgba(p: GeosParams, og: OutGrid, name: str, grids: Dict[str, Grid], mode: int = 0) -> np.ndarray:
    """RGBA8 (h, w, 4), row 0 = north. mode 0 = nearest, 1 = bilinear."""
    comps = _R[name]
    ga: List[np.ndarray] = []
    geo = np.zeros((6, 4))
    comp = np.zeros((3, 4))
    for k, (a, b, mn, mx, gamma) in enumerate(comps):
        for slot, ch in ((2 * k, a), (2 * k + 1, b)):
            if ch is None:
                ga.append(_DUMMY)
                continue
            g = grids[ch]
            ga.append(g.data)
            geo[slot] = (g.x0, g.dx, g.y0, g.dy)
        comp[k] = (mn, mx, 1.0 / gamma, 1.0 if b else 0.0)
    out = np.zeros((og.height, og.width, 4), dtype=np.uint8)
    dlon = np.radians(og.lons() - p.lon0)
    render_kernel(out, np.ascontiguousarray(og.lats()), np.sin(dlon), np.cos(dlon),
                  np.array([p.sat_radius, p.a, p.b]), *ga, geo, comp, int(mode))
    return out


def warmup() -> float:
    """Run the kernel once on a tiny dummy problem. Returns seconds spent."""
    t0 = time.perf_counter()
    n = 9
    g = Grid(np.full((n, n), 275.0, dtype=np.float32), -0.2, 0.4 / (n - 1), 0.2, -0.4 / (n - 1))
    og = OutGrid([-5, -5, 5, 5], 500_000.0)
    grids = {"ir_123": g, "ir_105": g, "ir_87": g}
    for mode in (0, 1):
        render_rgba(GeosParams.mtg(), og, "dust", grids, mode)
    return time.perf_counter() - t0


def cache_info() -> Tuple[int, int]:
    """(cache hits, cache misses) of the render kernel since import; misses > 0 ⇒ it was compiled."""
    st = render_kernel.stats
    return sum(st.cache_hits.values()), sum(st.cache_misses.values())


# ══════════════════════════════════════════════════════════════════════════════
#  SLOT-LEVEL DRIVER
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class Result:
    composite: str
    rgba: np.ndarray
    bounds: List[float]
    t_render: float
    t_read: float = 0.0       # only set on the first result of a slot (channels are loaded once per slot)


def render_composites(files: Sequence, composites: Sequence[str], bbox: str = "-81,-81,81,81",
                      res_km: float = 8.0, mode: int = 0, workers: int = 0,
                      flip_x: bool = True, max_pixels: int = 150_000_000) -> Iterator[Result]:
    """
    Load the UNION of the channels the composites need ONCE (the Rust CLI re-reads the files for every
    composite), then render each composite. Yields results one by one so the caller can overlap PNG
    encoding with the next render.
    """
    names = [find_recipe(c) for c in composites]
    bad = [c for c, n in zip(composites, names) if n is None]
    if bad:
        raise ValueError(f"unknown/unsupported composite(s): {bad}")
    og = OutGrid([float(v) for v in bbox.split(",")], res_km * 1000.0)
    if og.width * og.height > max_pixels:
        raise ValueError(f"output would be {og.width}x{og.height} px (> {max_pixels}); use a larger res or smaller bbox")
    chans = list(dict.fromkeys(c for n in names for c in recipe_channels(n)))
    t0 = time.perf_counter()
    slot: SlotData = load_slot(files, chans, flip_x=flip_x, workers=workers)
    t_read = time.perf_counter() - t0
    try:
        for i, n in enumerate(names):
            t1 = time.perf_counter()
            rgba = render_rgba(slot.params, og, n, slot.grids, mode)
            yield Result(n, rgba, og.bounds(), time.perf_counter() - t1, t_read if i == 0 else 0.0)
    finally:
        slot.close()

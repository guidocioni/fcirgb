"""
fcinumba_io  —  FCI L1C reader for the numba engine (port of fcirgb/src/fci.rs + calib.rs)
──────────────────────────────────────────────────────────────────────────────────────────
Deliberately imports NO numba: reader worker processes only need h5py + numpy, so they
start in ~0.1 s instead of paying the numba import.

What is faster than a literal port of the Rust reader
  • raw packed uint16 is read as-is (Rust converts every sample to f64 inside libhdf5)
  • calibration = 65536-entry lookup table per (channel, calibration constants), applied
    with one np.take  → exactly the same numbers as the formula, ~50x cheaper
  • chunk files can be read by several worker processes straight into shared memory
"""
from __future__ import annotations

import atexit
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

AU_KM = 149_597_870.7
MTG_A = 6_378_137.0
MTG_RF = 298.257_223_563
MTG_H = 35_786_400.0


# ── data classes ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class GeosParams:
    h: float          # satellite height above the ellipsoid (m)
    a: float          # semi-major axis (m)
    b: float          # semi-minor axis (m)
    lon0: float       # sub-satellite longitude (deg)

    @property
    def sat_radius(self) -> float:
        return self.h + self.a

    @staticmethod
    def from_inverse_flattening(h, a, rf, lon0):
        return GeosParams(h, a, a * (1.0 - 1.0 / rf), lon0)

    @staticmethod
    def mtg():
        return GeosParams.from_inverse_flattening(MTG_H, MTG_A, MTG_RF, 0.0)


@dataclass
class Grid:
    """Channel on its native grid (regular in scan angle). data: float32 C-contiguous, NaN = missing."""
    data: np.ndarray
    x0: float
    dx: float
    y0: float
    dy: float


@dataclass(frozen=True)
class _Decode:
    scale: float
    off: float
    fill: Optional[float]
    vr: Optional[Tuple[float, float]]


@dataclass
class _Chunk:
    path: str
    start_row: int
    nrows: int
    ncols: int


class SlotData:
    """Per-channel grids of one slot (+ projection). Call close() to release shared memory."""

    def __init__(self, params: GeosParams, grids: Dict[str, Grid], shms: list):
        self.params, self.grids, self._shms = params, grids, shms

    def close(self):
        self.grids = {}
        for shm in self._shms:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass
        self._shms = []


# ── calibration (calib.rs) ────────────────────────────────────────────────────
def rad_to_bt(rad, vc, a, b, c1, c2):
    rad = np.asarray(rad, dtype=np.float64)
    out = np.full(rad.shape, np.nan)
    ok = rad > 0.0
    out[ok] = (c2 * vc) / (a * np.log(1.0 + c1 * vc ** 3 / rad[ok])) - b / a
    return out


def rad_to_refl(rad, cesi, sun_earth_au):
    return 100.0 * np.asarray(rad, dtype=np.float64) * math.pi * sun_earth_au ** 2 / cesi


def is_reflective(ch: str) -> bool:
    return ch.startswith("vis") or ch.startswith("nir")


def _calibrate(rad: np.ndarray, consts: tuple) -> np.ndarray:
    if consts[0] == "refl":
        return rad_to_refl(rad, consts[1], consts[2])
    return rad_to_bt(rad, *consts[1:])


# ── h5py helpers ──────────────────────────────────────────────────────────────
def _attr_vec(ds, name) -> Optional[np.ndarray]:
    if name not in ds.attrs:
        return None
    try:
        return np.asarray(ds.attrs[name], dtype=np.float64).ravel()
    except Exception:
        return None


def _attr_f(ds, name) -> Optional[float]:
    v = _attr_vec(ds, name)
    return float(v[0]) if v is not None and v.size else None


def _scalar(h, path) -> Optional[float]:
    d = h.get(path)
    if d is None:
        return None
    v = np.asarray(d[()], dtype=np.float64).ravel()
    return float(v[0]) if v.size else None


def _need(h, path) -> float:
    v = _scalar(h, path)
    if v is None:
        raise RuntimeError(f"{path} missing")
    return v


def _decode_params(ds) -> _Decode:
    vr = _attr_vec(ds, "valid_range")
    return _Decode(_attr_f(ds, "scale_factor") if _attr_f(ds, "scale_factor") is not None else 1.0,
                   _attr_f(ds, "add_offset") if _attr_f(ds, "add_offset") is not None else 0.0,
                   _attr_f(ds, "_FillValue"),
                   (float(vr[0]), float(vr[1])) if vr is not None and vr.size == 2 else None)


def _scaled(raw_f64: np.ndarray, dp: _Decode) -> np.ndarray:
    """_FillValue / valid_range -> NaN, then scale_factor / add_offset (== Rust read_scaled)."""
    bad = np.zeros(raw_f64.shape, dtype=bool)
    if dp.fill is not None:
        bad |= raw_f64 == dp.fill
    if dp.vr is not None:
        bad |= (raw_f64 < dp.vr[0]) | (raw_f64 > dp.vr[1])
    out = raw_f64 * dp.scale + dp.off
    out[bad] = np.nan
    return out


def read_scaled(ds) -> np.ndarray:
    return _scaled(np.asarray(ds[()], dtype=np.float64), _decode_params(ds))


def read_projection(h) -> GeosParams:
    d = GeosParams.mtg()
    ds = h.get("data/mtg_geos_projection")
    if ds is None:
        return d
    hh = _attr_f(ds, "perspective_point_height") or d.h
    a = _attr_f(ds, "semi_major_axis") or d.a
    lon0 = _attr_f(ds, "longitude_of_projection_origin")
    lon0 = d.lon0 if lon0 is None else lon0
    b, rf = _attr_f(ds, "semi_minor_axis"), _attr_f(ds, "inverse_flattening")
    if b is not None:
        return GeosParams(hh, a, b, lon0)
    return GeosParams.from_inverse_flattening(hh, a, rf if rf is not None else MTG_RF, lon0)


def _earth_sun_au(h) -> float:
    d = h.get("state/celestial/earth_sun_distance")
    if d is not None:
        v = np.asarray(d[()], dtype=np.float64).ravel()
        if v.size:
            au = float(v.mean()) / AU_KM
            if math.isfinite(au) and au > 0.5:
                return au
    return 1.0


# ── LUT decode ────────────────────────────────────────────────────────────────
_LUT_CACHE: dict = {}


def _build_lut(dtype: np.dtype, dp: _Decode, consts: tuple) -> np.ndarray:
    codes = np.arange(65536, dtype=np.uint16).view(dtype)        # LUT is indexed by the unsigned bit pattern
    lut = _calibrate(_scaled(codes.astype(np.float64), dp), consts)
    return lut.astype(np.float32)


def _decode_into(raw: np.ndarray, dp: _Decode, consts: tuple, out: np.ndarray) -> None:
    if raw.dtype.itemsize == 2 and raw.dtype.kind in "iu":
        key = (raw.dtype.str, dp, consts)
        lut = _LUT_CACHE.get(key)
        if lut is None:
            if len(_LUT_CACHE) > 64:
                _LUT_CACHE.clear()
            lut = _LUT_CACHE[key] = _build_lut(raw.dtype, dp, consts)
        np.take(lut, raw.view(np.uint16), out=out, mode="clip")
    else:                                                          # generic (unpacked / 32-bit) fallback
        out[...] = _calibrate(_scaled(raw.astype(np.float64), dp), consts).astype(np.float32)


# ── file level ────────────────────────────────────────────────────────────────
def scan_files(files: Sequence, channels: Sequence[str]):
    """Cheap metadata pass: projection + (path, start_row, nrows, ncols) of every chunk per channel."""
    import h5py
    proj = None
    metas: Dict[str, List[_Chunk]] = {c: [] for c in channels}
    for f in files:
        with h5py.File(str(f), "r") as h:
            if proj is None and "data/mtg_geos_projection" in h:
                proj = read_projection(h)
            for ch in channels:
                base = f"data/{ch}/measured"
                ds = h.get(f"{base}/effective_radiance")
                if ds is None:                                     # TRAIL/HEAD chunk: no such channel
                    continue
                if len(ds.shape) != 2:
                    raise RuntimeError(f"{base}/effective_radiance: expected 2-D, got {ds.shape}")
                sr = _scalar(h, f"{base}/start_position_row")
                if sr is None:
                    raise RuntimeError(f"{base}/start_position_row missing")
                metas[ch].append(_Chunk(str(f), int(sr), ds.shape[0], ds.shape[1]))
    return proj or GeosParams.mtg(), metas


def _axes(path: str, ch: str):
    import h5py
    with h5py.File(path, "r") as h:
        base = f"data/{ch}/measured"
        return read_scaled(h[f"{base}/x"]), read_scaled(h[f"{base}/y"])


def read_file_into(path: str, jobs: Sequence[Tuple[str, int]], grids: Dict[str, np.ndarray]) -> None:
    """Read+calibrate every (channel, row_offset) of one chunk file straight into the full-grid arrays."""
    import h5py
    with h5py.File(path, "r") as h:
        sed = None
        for ch, off in jobs:
            base = f"data/{ch}/measured"
            ds = h.get(f"{base}/effective_radiance")
            if ds is None:
                continue
            dp = _decode_params(ds)
            if is_reflective(ch):
                cesi = _need(h, f"{base}/channel_effective_solar_irradiance")
                if sed is None:
                    sed = _earth_sun_au(h)
                consts = ("refl", cesi, sed)
            else:
                g = lambda n: _need(h, f"{base}/{n}")
                consts = ("bt", g("radiance_to_bt_conversion_coefficient_wavenumber"),
                          g("radiance_to_bt_conversion_coefficient_a"),
                          g("radiance_to_bt_conversion_coefficient_b"),
                          g("radiance_to_bt_conversion_constant_c1"),
                          g("radiance_to_bt_conversion_constant_c2"))
            raw = ds[()]
            _decode_into(raw, dp, consts, grids[ch][off:off + raw.shape[0]])


# ── process pool (shared-memory parallel read) ────────────────────────────────
_POOL = None
_POOL_N = 0


def _noop():
    import h5py  # noqa: F401  (pre-import so the first real task is not slowed)
    return 0


def get_pool(n: int):
    global _POOL, _POOL_N
    if _POOL is None or _POOL_N != n:
        shutdown_pool()
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"))
        _POOL_N = n
    return _POOL


def prestart_pool(n: int) -> None:
    """Start the workers now (non-blocking) so their start-up overlaps with the numba import/compile."""
    pool = get_pool(n)
    for _ in range(n):
        pool.submit(_noop)


def shutdown_pool():
    global _POOL, _POOL_N
    if _POOL is not None:
        _POOL.shutdown(wait=False, cancel_futures=True)
    _POOL, _POOL_N = None, 0


atexit.register(shutdown_pool)


def _attach(name):
    from multiprocessing import shared_memory
    try:
        return shared_memory.SharedMemory(name=name, track=False)   # Python >= 3.13
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def _worker(task):
    path, jobs, spec = task
    shms, grids = [], {}
    try:
        for ch, _ in jobs:
            if ch not in grids:
                name, shape = spec[ch]
                shm = _attach(name)
                shms.append(shm)
                grids[ch] = np.ndarray(shape, dtype=np.float32, buffer=shm.buf)
        read_file_into(path, jobs, grids)
    finally:
        grids.clear()
        for s in shms:
            s.close()
    return 0


# ── slot loader ───────────────────────────────────────────────────────────────
def load_slot(files: Sequence, channels: Sequence[str], flip_x: bool = True, workers: int = 0) -> SlotData:
    """
    Stitch the chunk files of one slot into one float32 grid per channel.
    Placement uses the relative start_position_row; pixel steps come from the data itself
    (same rules as fci.rs `assemble`). workers>1 reads chunk files in parallel processes.
    """
    channels = list(dict.fromkeys(channels))
    params, metas = scan_files(files, channels)
    plan = {}
    for ch in channels:
        cs = sorted(metas[ch], key=lambda c: c.start_row)
        if not cs:
            raise RuntimeError(f"channel {ch} not found in any of the {len(files)} input files")
        ncols, first = cs[0].ncols, cs[0]
        if ncols < 2 or first.nrows < 2:
            raise RuntimeError(f"{ch}: chunk too small to infer pixel spacing")
        for c in cs:
            if c.ncols != ncols:
                raise RuntimeError(f"{ch}: chunks have different widths ({c.ncols} vs {ncols})")
        x, y = _axes(first.path, ch)
        if x.size != ncols or y.size != first.nrows:
            raise RuntimeError(f"{ch}: coordinate lengths ({y.size}, {x.size}) do not match chunk shape")
        dx = (x[-1] - x[0]) / (ncols - 1.0)
        dy = (y[-1] - y[0]) / (first.nrows - 1.0)
        x0, y0 = float(x[0]), float(y[0])
        if flip_x:                       # real FCI files store x mirrored vs the CGMS/PROJ convention
            x0, dx = -x0, -dx
        mn = cs[0].start_row
        total = max(c.start_row - mn + c.nrows for c in cs)
        plan[ch] = (cs, mn, total, ncols, x0, float(dx), y0, float(dy))

    use_pool = workers and workers > 1
    shms, arrays, spec = [], {}, {}
    if use_pool:
        from multiprocessing import shared_memory
    for ch in channels:
        _, _, total, ncols, *_ = plan[ch]
        if use_pool:
            shm = shared_memory.SharedMemory(create=True, size=total * ncols * 4)
            shms.append(shm)
            arr = np.ndarray((total, ncols), dtype=np.float32, buffer=shm.buf)
            spec[ch] = (shm.name, (total, ncols))
        else:
            arr = np.empty((total, ncols), dtype=np.float32)
        arr.fill(np.nan)
        arrays[ch] = arr

    by_file: Dict[str, List[Tuple[str, int]]] = {}
    for ch in channels:
        cs, mn, *_ = plan[ch]
        for c in cs:
            by_file.setdefault(c.path, []).append((ch, c.start_row - mn))

    done = False
    if use_pool and len(by_file) > 1:
        try:
            pool = get_pool(workers)
            list(pool.map(_worker, [(p, j, spec) for p, j in by_file.items()], chunksize=1))
            done = True
        except Exception as e:                                     # never lose the render because of the pool
            print(f"      ! parallel read failed ({type(e).__name__}: {e}) → serial fallback", flush=True)
            shutdown_pool()
            for a in arrays.values():
                a.fill(np.nan)
    if not done:
        for p, j in by_file.items():
            read_file_into(p, j, arrays)

    grids = {ch: Grid(arrays[ch], *plan[ch][4:]) for ch in channels}
    return SlotData(params, grids, shms)


# ── fast PNG writer (pigz-style parallel deflate; no extra dependencies) ──────
def write_png_fast(path, rgba: np.ndarray, text: dict, level: int = 1, threads: int = 4,
                   block_rows: int = 256) -> None:
    """
    Lossless RGBA8 PNG. PIL's encoder is single-threaded (~0.7 s for 2049x3685); here the image is split
    into row blocks, each deflated independently (Z_SYNC_FLUSH, byte aligned) in a thread pool
    (zlib releases the GIL), then stitched into ONE valid zlib stream (header + blocks + adler32).
    Filter type 0 (none). tEXt chunks are written like fcirgb does.
    """
    import struct
    import zlib
    from concurrent.futures import ThreadPoolExecutor
    h, w, _ = rgba.shape
    rows = np.empty((h, 1 + w * 4), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = rgba.reshape(h, w * 4)
    flat = rows.reshape(-1)
    rb = rows.shape[1]
    starts = list(range(0, h, block_rows))

    def comp(i):
        s = starts[i]
        e = min(h, s + block_rows)
        c = zlib.compressobj(level, zlib.DEFLATED, -15)
        last = (i == len(starts) - 1)
        data = c.compress(memoryview(flat[s * rb:e * rb]))
        return data + c.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)

    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        parts = list(ex.map(comp, range(len(starts))))
    body = b"\x78\x01" + b"".join(parts) + struct.pack(">I", zlib.adler32(flat) & 0xFFFFFFFF)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)))
        for k, v in text.items():
            f.write(chunk(b"tEXt", k.encode("latin-1") + b"\x00" + str(v).encode("latin-1")))
        f.write(chunk(b"IDAT", body))
        f.write(chunk(b"IEND", b""))

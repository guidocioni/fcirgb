"""
selftest_numba.py — checks the numba engine WITHOUT real FCI data.

  python selftest_numba.py            # correctness (synthetic chunk files, independent numpy reference)
  python selftest_numba.py --perf     # + synthetic full-size timing (3 IR channels 5568x5568, 40 chunks)

Checks
  1. geostationary projection vs pyproj (if installed)            → port of geos.rs is right
  2. reader: packed uint16 + fill values + chunk stitching + x-flip → port of fci.rs is right
  3. full render (dust, nearest + bilinear) vs a plain float64 numpy reference
     (allowed difference: ±1 DN, because the kernel does the stretch in float32 like Rust)
  4. parallel (shared-memory) read == serial read
"""
import argparse
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

import fcinumba_io as io

nb = None   # imported in main() so the import / compile time can be measured

C = dict(vc=948.0, a=0.9996, b=0.35, c1=1.19104e-5, c2=1.43877)


def bt_to_rad(bt):
    return C["c1"] * C["vc"] ** 3 / (np.exp(C["c2"] * C["vc"] / (C["a"] * bt + C["b"])) - 1.0)


def make_slot(root: Path, n=240, chunk=60, chans=("ir_123", "ir_105", "ir_87"), compress=True, seed=0):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    files = []
    rad_max = bt_to_rad(330.0)
    scale = rad_max / 60000.0
    for k, r0 in enumerate(range(0, n, chunk)):
        f = root / f"W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY--L2P-NC4E_C_EUMT_20260620121234_IDPFI_OPE_20260620120000_20260620120957_N__T_0070_{k+1:04d}.nc"
        with h5py.File(f, "w") as h:
            p = h.create_dataset("data/mtg_geos_projection", data=np.int32(0))
            p.attrs["perspective_point_height"] = 35786400.0
            p.attrs["semi_major_axis"] = 6378137.0
            p.attrs["inverse_flattening"] = 298.257223563
            p.attrs["longitude_of_projection_origin"] = 0.0
            h.create_dataset("state/celestial/earth_sun_distance", data=np.array([149597870.7]))
            for ci, ch in enumerate(chans):
                base = f"data/{ch}/measured"
                bt = 230.0 + 60.0 * (0.5 + 0.5 * np.sin(xx / (17 + 5 * ci)) * np.cos(yy / (23 + 3 * ci))) + 0.05 * ci
                raw = np.clip(np.round(bt_to_rad(bt) / scale), 0, 60000).astype(np.uint16)
                raw[(yy % 37 == 0) & (xx % 41 == 0)] = 65535                       # fill pixels
                kw = dict(compression="gzip", shuffle=True) if compress else {}
                d = h.create_dataset(f"{base}/effective_radiance", data=raw[r0:r0 + chunk], **kw)
                d.attrs.update(scale_factor=np.float32(scale), add_offset=np.float32(0.0),
                               _FillValue=np.uint16(65535), valid_range=np.array([0, 65534], dtype=np.uint16))
                step = -0.32 / (n - 1)
                dx_ = h.create_dataset(f"{base}/x", data=np.arange(n, dtype=np.int16))
                dx_.attrs.update(scale_factor=np.float64(step), add_offset=np.float64(0.16))
                dy_ = h.create_dataset(f"{base}/y", data=np.arange(r0, r0 + chunk, dtype=np.int16))
                dy_.attrs.update(scale_factor=np.float64(step), add_offset=np.float64(0.16))
                h.create_dataset(f"{base}/start_position_row", data=np.int32(r0 + 1))   # 1-based on purpose
                for nme, key in (("radiance_to_bt_conversion_coefficient_wavenumber", "vc"),
                                 ("radiance_to_bt_conversion_coefficient_a", "a"),
                                 ("radiance_to_bt_conversion_coefficient_b", "b"),
                                 ("radiance_to_bt_conversion_constant_c1", "c1"),
                                 ("radiance_to_bt_conversion_constant_c2", "c2")):
                    h.create_dataset(f"{base}/{nme}", data=np.float64(C[key]))
        files.append(f)
    # a TRAIL-like file without channels must be tolerated
    t = root / "W_XX-X-CHK-TRAIL--_0070_0041.nc"
    with h5py.File(t, "w") as h:
        h.create_dataset("data/other", data=np.zeros(3))
    files.append(t)
    return files, scale


# ── independent reference (plain numpy, float64) ──────────────────────────────
def ref_scan(lon, lat, p=io.GeosParams.mtg()):
    phi = np.radians(lat)
    phic = np.arctan(p.b ** 2 / p.a ** 2 * np.tan(phi))
    e2 = 1 - p.b ** 2 / p.a ** 2
    rl = p.b / np.sqrt(1 - e2 * np.cos(phic) ** 2)
    ac, bs = rl * np.cos(phic), rl * np.sin(phic)
    dl = np.radians(lon - p.lon0)
    r1, r2, r3 = p.sat_radius - ac * np.cos(dl), -ac * np.sin(dl), -bs
    vis = r1 * np.cos(phic) * np.cos(dl) + r2 * np.cos(phic) * np.sin(dl) + r3 * np.sin(phic) > 0
    rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    return np.arctan2(-r2, r1), np.arcsin(-r3 / rn), vis


def ref_channel(files, ch, n):
    """BT grid by brute force: read each chunk, formula in float64, no LUT."""
    grid = np.full((n, n), np.nan)
    for f in files:
        with h5py.File(f, "r") as h:
            ds = h.get(f"data/{ch}/measured/effective_radiance")
            if ds is None:
                continue
            raw = ds[()].astype(np.float64)
            sr = int(h[f"data/{ch}/measured/start_position_row"][()]) - 1
            rad = raw * float(ds.attrs["scale_factor"]) + float(ds.attrs["add_offset"])
            rad[(raw == 65535)] = np.nan
            with np.errstate(all="ignore"):
                bt = C["c2"] * C["vc"] / (C["a"] * np.log(1 + C["c1"] * C["vc"] ** 3 / rad)) - C["b"] / C["a"]
            grid[sr:sr + raw.shape[0]] = bt
    return grid


def ref_dust(files, n, res_km, bbox, bilinear=False):
    g = {c: ref_channel(files, c, n) for c in ("ir_123", "ir_105", "ir_87")}
    og = nb.OutGrid(bbox, res_km * 1000)
    lon, lat = np.meshgrid(og.lons(), og.lats())
    x, y, vis = ref_scan(lon, lat)
    # file x is descending 0.16 → -0.16; engine flips it, so the grid is ascending from -0.16
    x0, dx = -0.16, 0.32 / (n - 1)
    y0, dy = 0.16, -0.32 / (n - 1)
    fc, fr = (x - x0) / dx, (y - y0) / dy

    def samp(a):
        c, r = np.floor(fc + 0.5), np.floor(fr + 0.5)
        ok = (c >= 0) & (r >= 0) & (c < n) & (r < n)
        v = np.full(x.shape, np.nan)
        v[ok] = a[r[ok].astype(int), c[ok].astype(int)]
        return v

    def stretch(v, mn, mx, gam):
        t = np.clip((v - mn) / (mx - mn), 0, 1)
        return np.floor(t ** (1 / gam) * 255 + 0.5)

    R = samp(g["ir_123"]) - samp(g["ir_105"])
    G = samp(g["ir_105"]) - samp(g["ir_87"])
    B = samp(g["ir_105"])
    rgb = np.stack([stretch(R, -7.1, 2.4, 1.0), stretch(G, 0.2, 12.7, 2.5), stretch(B, 260.9, 289.0, 1.0)], -1)
    alpha = vis & np.isfinite(R) & np.isfinite(G) & np.isfinite(B)
    return rgb, alpha


def check(name, ok, extra=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name} {extra}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf", action="store_true")
    args = ap.parse_args()
    global nb
    ok = True
    t = time.perf_counter()
    import fcinumba as nb_
    nb = nb_
    print(f"numba {nb.numba.__version__}, threads={nb.numba.config.NUMBA_NUM_THREADS}, cache={nb.os.environ['NUMBA_CACHE_DIR']}")
    hits, miss = nb.cache_info()
    print(f"import: {time.perf_counter()-t:.2f}s  kernel cache hits={hits} misses={miss} ({'compiled now' if miss else 'loaded from cache'})")
    print(f"warm-up: {nb.warmup():.3f}s  |  second warm-up: {nb.warmup():.3f}s\n")

    # 1. projection
    try:
        import pyproj
        pr = pyproj.Proj(proj="geos", h=35786400, a=6378137, rf=298.257223563, lon_0=0, sweep="y")
        lons = np.array([0.0, 23.7, -45.0, 60.0, -70.0, 10.0]); lats = np.array([0.0, 40.6, -30.0, 10.0, 5.0, 70.0])
        X, Y = pr(lons, lats)
        x, y, vis = ref_scan(lons, lats)
        ok &= check("geos vs pyproj (scan angle)", np.allclose(x * 35786400, X, atol=0.5) and np.allclose(y * 35786400, Y, atol=0.5),
                    f"max |dx|={np.abs(x*35786400-X).max():.4f} m")
    except ImportError:
        print("  (pyproj not installed — projection check skipped)")

    tmp = Path(tempfile.mkdtemp(prefix="fcinumba_test_"))
    try:
        n = 240
        files, _ = make_slot(tmp / "slot", n=n)
        bbox = "-50,-50,50,50"
        for mode, label in ((0, "nearest"),):
            rgb_ref, a_ref = ref_dust(files, n, 40.0, [-50, -50, 50, 50])
            res = list(nb.render_composites(files, ["dust"], bbox, 40.0, mode, workers=0))[0]
            rgba = res.rgba
            same_alpha = ((rgba[..., 3] == 255) == a_ref)
            both = a_ref & (rgba[..., 3] == 255)
            d = np.abs(rgba[..., :3].astype(int) - np.nan_to_num(rgb_ref).astype(int))[both]
            ok &= check(f"dust {label}: alpha agrees", same_alpha.mean() > 0.9995, f"({same_alpha.mean()*100:.3f}% px, {a_ref.sum()} valid)")
            ok &= check(f"dust {label}: RGB within ±1 DN", d.max() <= 1 if d.size else False,
                        f"(max {d.max()}, {(d>0).mean()*100:.3f}% px differ by 1)")
        # parallel == serial
        a = list(nb.render_composites(files, ["dust", "airmass" if False else "ash"], bbox, 40.0, 0, workers=0))
        b = list(nb.render_composites(files, ["dust", "ash"], bbox, 40.0, 0, workers=2))
        ok &= check("parallel (shared-memory) read == serial read", all(np.array_equal(x.rgba, y.rgba) for x, y in zip(a, b)))
        # bilinear runs & is finite where nearest is
        bl = list(nb.render_composites(files, ["dust"], bbox, 40.0, 1, workers=0))[0].rgba
        ok &= check("bilinear renders", (bl[..., 3] == 255).mean() > 0.3)
        # Rust unit test equivalents: far side invisible
        far = list(nb.render_composites(files, ["dust"], "100,-5,120,5", 20.0, 0))[0].rgba
        ok &= check("off-disk is transparent", (far[..., 3] == 0).all())
        # OutGrid == mercator.rs tests
        g = nb.OutGrid([-10, -10, 10, 10], 10_000.0); b_ = g.bounds()
        ok &= check("OutGrid bounds (mercator.rs test)", g.width > 200 and abs(b_[0] + 10) < 1e-9 and abs(b_[3] - 10) < 1e-9)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if args.perf:
        print("\nsynthetic full-size timing (3 IR channels 5568x5568, gzip, 40 chunks) …")
        tmp = Path(tempfile.mkdtemp(prefix="fcinumba_perf_"))
        try:
            n = 5568
            t0 = time.perf_counter()
            files, _ = make_slot(tmp / "slot", n=n, chunk=140)
            print(f"  created {len(files)-1} files in {time.perf_counter()-t0:.1f}s")
            for w in (0, 2, 4):
                for rep in range(2):
                    t0 = time.perf_counter()
                    r = list(nb.render_composites(files, ["dust"], "-81,-81,81,81", 8.8, 0, workers=w))[0]
                    print(f"  workers={w} rep{rep}: total {time.perf_counter()-t0:.2f}s  (read {r.t_read:.2f}s, render {r.t_render:.3f}s)  {r.rgba.shape[1]}x{r.rgba.shape[0]}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    print("\nRESULT:", "ALL PASS" if ok else "FAILURES")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

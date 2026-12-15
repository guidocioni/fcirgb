"""Projections (merc / latlon / geos), GeoTIFF, world files, single channels, --sunz and --night.

Every output is read back with GDAL (through rasterio) and checked against the synthetic truth,
pyproj and pvlib, i.e. tools that share no code with fcirgb.
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image
from pyproj import Transformer

import reference as ref
from synth_fci import H, make_slot

rasterio = pytest.importorskip("rasterio")

GEOS = Transformer.from_crs("EPSG:4326", "+proj=geos +h=35786400 +a=6378137 +rf=298.257223563 +lon_0=0 +sweep=y", always_xy=True)
N = 120  # 2 km columns of the synthetic slot (1 km channels: 2N)


@pytest.fixture(scope="module")
def noon(tmp_path_factory):
    d = tmp_path_factory.mktemp("noon")
    return d, make_slot(d, start="20260620120000", n=N)


@pytest.fixture(scope="module")
def midnight(tmp_path_factory):
    d = tmp_path_factory.mktemp("midnight")
    return d, make_slot(d, start="20260620000000", n=N)


def one(d, ext):
    files = sorted(d.glob(f"*{ext}"))
    assert len(files) == 1, files
    return files[0]


def tif(run, tmp_path, what, slot, *opts):
    out = tmp_path / "o"
    run("render", what, slot, "-o", out, "--format", "tif", *opts)
    with rasterio.open(one(out, ".tif")) as ds:
        return ds.read(), ds.transform, ds.crs, ds.tags()


def centres(tr, h, w):
    xs = tr.c + (np.arange(w) + 0.5) * tr.a
    ys = tr.f + (np.arange(h) + 0.5) * tr.e
    return np.meshgrid(xs, ys)


# ----------------------------------------------------------------- geostationary ----
@pytest.mark.parametrize("ch,size", [("ir_105", N), ("vis_06", 2 * N)])
def test_geos_native_is_the_source_grid(run, tmp_path, noon, ch, size):
    slot, truth = noon
    t = truth.channels[ch]
    a, tr, crs, tags = tif(run, tmp_path, ch, slot, "--proj", "geos")
    assert a.shape == (1, size, size)
    assert "geos" in crs.to_proj4() and "35786400" in crs.to_proj4()
    assert tr.a == pytest.approx(t.dx * H) and tr.e == pytest.approx(t.dy * H)
    assert tr.c == pytest.approx((t.x0 - t.dx / 2) * H) and tr.f == pytest.approx((t.y0 - t.dy / 2) * H)
    v = a[0]
    assert np.array_equal(np.isnan(v), np.isnan(t.values))
    np.testing.assert_allclose(v, t.values, atol=1e-3)
    assert tags["fcirgb_units"].endswith("K" if ch.startswith("ir") else "%")


def test_geos_bbox_is_a_window_of_the_full_disk(run, tmp_path, noon):
    slot, _ = noon
    full, trf, _, _ = tif(run, tmp_path / "f", "ir_105", slot, "--proj", "geos")
    part, trp, _, _ = tif(run, tmp_path / "p", "ir_105", slot, "--proj", "geos", "--bbox=0,0,30,30")
    assert part.shape[1] < full.shape[1] / 2
    c0 = round((trp.c - trf.c) / trf.a)
    r0 = round((trp.f - trf.f) / trf.e)
    sub = full[0, r0 : r0 + part.shape[1], c0 : c0 + part.shape[2]]
    assert np.array_equal(sub, part[0], equal_nan=True)
    # the requested lon/lat box lies inside the window
    for lon, lat in [(0, 0), (30, 30), (0, 30), (30, 0)]:
        x, y = GEOS.transform(lon, lat)
        assert trp.c <= x <= trp.c + part.shape[2] * trp.a and trp.f + part.shape[1] * trp.e <= y <= trp.f


def test_geos_mixed_resolution_composite_png(run, tmp_path, noon):
    slot, _ = noon
    out = tmp_path / "o"
    run("render", "day_microphysics", slot, "-o", out, "--proj", "geos", "--world-file")
    png = one(out, ".png")
    assert Image.open(png).size == (2 * N, 2 * N)  # 1 km grid of the finest channel
    with rasterio.open(png) as ds:
        assert "geos" in ds.crs.to_proj4()
    assert "fcirgb:bounds" not in Image.open(png).text


# ----------------------------------------------------------------- lat/lon ----
def test_latlon_float_matches_pyproj_reference(run, tmp_path, noon):
    slot, truth = noon
    a, tr, crs, _ = tif(run, tmp_path, "ir_105", slot, "--proj", "latlon", "--bbox=-30,-30,30,30", "--res", "0.5deg")
    assert crs.to_epsg() == 4326
    assert a.shape == (1, 120, 120)
    assert (tr.c, tr.f, tr.a, tr.e) == pytest.approx((-30, 30, 0.5, -0.5))
    lon, lat = centres(tr, 120, 120)
    x, y = GEOS.transform(lon, lat)
    expect = ref.nearest(truth.channels["ir_105"], x / H, y / H)
    both = np.isfinite(expect) & np.isfinite(a[0])
    assert both.mean() > 0.95
    np.testing.assert_allclose(a[0][both], expect[both], atol=1e-3)


def test_latlon_res_in_km(run, tmp_path, noon):
    slot, _ = noon
    _, tr, _, _ = tif(run, tmp_path, "dust", slot, "--proj", "latlon", "--bbox=0,0,10,10", "--res", "11.1319490793")
    assert tr.a == pytest.approx(0.1)


# ----------------------------------------------------------------- GeoTIFF / PNG / world file ----
def test_merc_geotiff_equals_png(run, tmp_path, noon):
    slot, _ = noon
    run("render", "dust", slot, "-o", tmp_path / "p", "--bbox=-30,-30,30,30", "--res", "20")
    a, tr, crs, tags = tif(run, tmp_path, "dust", slot, "--bbox=-30,-30,30,30", "--res", "20")
    png = Image.open(one(tmp_path / "p", ".png"))
    assert np.array_equal(np.moveaxis(a, 0, -1), np.asarray(png))
    assert crs.to_epsg() == 3857
    x0, y0, x1, y1 = map(float, png.text["fcirgb:extent"].split(","))
    assert (tr.c, tr.f, tr.c + a.shape[2] * tr.a, tr.f + a.shape[1] * tr.e) == pytest.approx((x0, y1, x1, y0))
    assert tags["fcirgb_bounds"] == png.text["fcirgb:bounds"]


@pytest.mark.parametrize("proj,epsg", [("merc", 3857), ("latlon", 4326)])
def test_world_file_is_read_by_gdal(run, tmp_path, noon, proj, epsg):
    slot, _ = noon
    out = tmp_path / "o"
    run("render", "dust", slot, "-o", out, "--proj", proj, "--bbox=-20,-10,20,10", "--res", "25", "--world-file")
    png = one(out, ".png")
    assert png.with_suffix(".pgw").exists()
    x0, y0, x1, y1 = map(float, Image.open(png).text["fcirgb:extent"].split(","))
    with rasterio.open(png) as ds:
        assert ds.crs.to_epsg() == epsg
        assert (ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top) == pytest.approx((x0, y0, x1, y1))


def test_compress_levels_are_lossless(run, tmp_path, noon):
    slot, _ = noon
    a1, *_ = tif(run, tmp_path / "a", "dust", slot, "--compress", "fast")
    a2, *_ = tif(run, tmp_path / "b", "dust", slot, "--compress", "best")
    assert np.array_equal(a1, a2)


def test_single_channel_needs_tif(run, noon, tmp_path):
    slot, _ = noon
    r = run("render", "ir_105", slot, "-o", tmp_path, check=False)
    assert r.returncode != 0 and "--format tif" in r.stderr
    r = run("render", "dust", slot, "-o", tmp_path, "--res", "native", check=False)
    assert r.returncode != 0 and "geos" in r.stderr


# ----------------------------------------------------------------- sun ----
def test_sunz_divides_by_cos_sza_from_pvlib(run, tmp_path, noon):
    pvlib = pytest.importorskip("pvlib")
    slot, _ = noon
    opts = ["--proj", "latlon", "--bbox=-60,-60,60,60", "--res", "2deg"]
    raw, tr, _, _ = tif(run, tmp_path / "r", "vis_06", slot, *opts)
    cor, _, _, _ = tif(run, tmp_path / "c", "vis_06", slot, *opts, "--sunz")
    lon, lat = centres(tr, raw.shape[1], raw.shape[2])
    t = datetime(2026, 6, 20, 12, 5, tzinfo=timezone.utc)  # slot start + 5 min
    sp = pvlib.solarposition.get_solarposition([t] * lon.size, lat.ravel(), lon.ravel())
    sza = sp["zenith"].to_numpy().reshape(lon.shape)
    ok = np.isfinite(raw[0]) & (sza < 75)
    assert ok.sum() > 300
    np.testing.assert_allclose(cor[0][ok], raw[0][ok] / np.cos(np.radians(sza[ok])), rtol=0.01)


def test_night_blend(run, tmp_path, noon, midnight):
    for (slot, _), expect_from in ((midnight, "dust"), (noon, "natural_color")):
        o = tmp_path / slot.name
        run("render", "natural_color", slot, "-o", o / "b", "--night", "dust", "--bbox=-30,-30,30,30", "--res", "20")
        run("render", expect_from, slot, "-o", o / "e", "--bbox=-30,-30,30,30", "--res", "20")
        b = one(o / "b", ".png")
        assert "natural_color+night_dust" not in b.name and "natural_color+dust" in b.name
        assert np.array_equal(np.asarray(Image.open(b)), np.asarray(Image.open(one(o / "e", ".png"))))


def test_sun_options_need_a_slot_time(run, tmp_path, noon):
    slot, truth = noon
    bare = tmp_path / "bare"
    bare.mkdir()
    for f in truth.files:
        if "BODY" in f.name:
            (bare / f"chunk{f.name[-7:]}").write_bytes(f.read_bytes())
    r = run("render", "natural_color", bare, "-o", tmp_path / "o", "--sunz", check=False)
    assert r.returncode != 0 and "slot time" in r.stderr

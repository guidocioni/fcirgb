"""Tests of the Python module (PyO3 bindings, see docs/PYTHON.md).

Skipped unless the module is installed:  pip install maturin && maturin develop
The in-memory results are compared pixel for pixel with the files the CLI writes for the same
options, so the Python API is checked against the already-tested command line.
"""

import threading

import numpy as np
import pytest

fcirgb = pytest.importorskip("fcirgb._fcirgb") and pytest.importorskip("fcirgb")

from synth_fci import make_slot  # noqa: E402  (tests/ is on pythonpath)


@pytest.fixture(scope="module")
def slots(tmp_path_factory):
    root = tmp_path_factory.mktemp("pyslots")
    make_slot(root / "a", n=160)
    make_slot(root / "b", n=160, start="20260620121000", cycle=71)
    return root


def _png(path):
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGBA"))


def _cli_file(run, tmp_path, *args):
    out = tmp_path / "cli"
    run("render", *args, "-o", out, "--overwrite")
    files = sorted(p for p in out.iterdir() if p.suffix in (".png", ".tif"))
    assert files
    return files


# ---- metadata helpers ------------------------------------------------------------
def test_version_channels_recipes():
    assert fcirgb.__version__.count(".") == 2
    assert "ir_105" in fcirgb.CHANNELS and len(fcirgb.CHANNELS) == 16
    r = {x.name: x for x in fcirgb.recipes()}
    assert r["dust"].channels == ("ir_123", "ir_105", "ir_87") and not r["dust"].daytime
    assert r["natural_color"].daytime


def test_find_slots(slots):
    s = fcirgb.find_slots(slots)
    assert [x.timestamp for x in s] == ["20260620T120000", "20260620T121000"]
    assert all(f.endswith(".nc") for f in s[0].files)
    assert fcirgb.find_slots([slots / "a"])[0].start == "20260620120000"
    with pytest.raises(fcirgb.FcirgbError):
        fcirgb.find_slots("/definitely/not/here")


def test_info(slots):
    body = next(f for f in fcirgb.find_slots(slots / "a")[0].files if "BODY" in f)
    txt = fcirgb.info(body)
    assert "ir_105" in txt and "projection" in txt


# ---- in-memory rendering == CLI files ------------------------------------------------
def test_rgb_matches_cli_png(slots, run, tmp_path):
    opts = dict(bbox=(-30, -20, 30, 40), res=8, coastlines=True, borders="red", grid=15, label="T {time}")
    scene = fcirgb.render("dust", slots / "a", **opts)
    (png,) = _cli_file(
        run, tmp_path, "dust", slots / "a", "--bbox=-30,-20,30,40", "--res", "8",
        "--coastlines", "--borders=red", "--grid=15", "--label=T {time}",
    )
    d = scene["dust"]
    assert d.data.dtype == np.uint8 and d.data.shape == (scene.grid.height, scene.grid.width, 4)
    assert np.array_equal(d.data, _png(png))
    assert d.valid.any()


@pytest.mark.parametrize("proj,extra", [("latlon", ["--res", "0.2deg"]), ("geos", [])])
def test_channel_matches_cli_geotiff(slots, run, tmp_path, proj, extra):
    rasterio = pytest.importorskip("rasterio")
    kw = {"res": "0.2deg"} if extra else {}
    scene = fcirgb.render("ir_105", slots / "a", proj=proj, **kw)
    (tif,) = _cli_file(run, tmp_path, "ir_105", slots / "a", "--proj", proj, "--format", "tif", *extra)
    with rasterio.open(tif) as ds:
        ref = ds.read(1)
        assert ds.transform.to_gdal() == pytest.approx(scene.grid.geotransform)
    got = scene["ir_105"].data
    assert got.dtype == np.float32 and got.shape == ref.shape
    assert np.array_equal(got, ref, equal_nan=True)
    assert scene["ir_105"].units == "brightness temperature K"


def test_several_products_and_blend(slots, run, tmp_path):
    scene = fcirgb.render(["natural_color", "airmass"], slots / "a", night="fog", sunz=True, res=10,
                          resample="bilinear")
    assert list(scene) == ["natural_color+fog", "airmass"]
    files = _cli_file(run, tmp_path, "natural_color,airmass", slots / "a", "--night", "fog", "--sunz",
                      "--res", "10", "--resample", "bilinear")
    by_name = {f.name.split("_", 1)[1]: f for f in files}
    for name, prod in scene.items():
        f = next(v for k, v in by_name.items() if k.startswith(name + "_"))
        assert np.array_equal(prod.data, _png(f)), name


# ---- slots -----------------------------------------------------------------------------
def test_slot_selection(slots):
    with pytest.raises(fcirgb.FcirgbError, match="2 slots"):
        fcirgb.render("dust", slots, res=20)
    a = fcirgb.render("dust", slots, slot=0, res=20)
    b = fcirgb.render("dust", slots, slot="20260620T121000", res=20)
    c = fcirgb.render("dust", slots, slot=fcirgb.find_slots(slots)[1], res=20)
    assert a.timestamp == "20260620T120000" and b.timestamp == c.timestamp == "20260620T121000"
    with pytest.raises(fcirgb.FcirgbError, match="not found"):
        fcirgb.render("dust", slots, slot="19990101T000000")
    assert [s.timestamp for s in fcirgb.iter_render("dust", slots, res=20)] == [a.timestamp, b.timestamp]


# ---- grid / georeferencing ------------------------------------------------------------
def test_grid_coordinates(slots):
    pyproj = pytest.importorskip("pyproj")
    for proj, kw in (("merc", {"res": 20}), ("latlon", {"res": "0.5deg"}), ("geos", {"res": 20})):
        g = fcirgb.render("dust", slots / "a", proj=proj, **kw).grid
        lon, lat = g.lonlat()
        assert lon.shape == g.shape
        x, y = np.meshgrid(g.x(), g.y())
        t = pyproj.Transformer.from_crs(g.crs, "EPSG:4326", always_xy=True)
        elon, elat = t.transform(x, y)
        ok = np.isfinite(lon)
        assert ok.mean() > 0.5
        assert np.allclose(lon[ok], elon[ok], atol=1e-6) and np.allclose(lat[ok], elat[ok], atol=1e-6), proj
    m = fcirgb.render("dust", slots / "a", res=20).grid
    assert m.crs == "EPSG:3857" and m.bounds[0] == pytest.approx(-75)
    left, right, bottom, top = m.imshow_extent
    assert left < right and bottom < top


def test_projection_helpers():
    pyproj = pytest.importorskip("pyproj")
    lon = np.array([[0.0, 23.7, -45.0], [60.0, 120.0, 10.0]])
    lat = np.array([[0.0, 40.6, -30.0], [10.0, 0.0, 85.0]])
    x, y = fcirgb.lonlat_to_scan(lon, lat)
    assert x.shape == lon.shape
    assert np.isnan(x[1, 1]) and np.isnan(x[1, 2])  # far side / beyond the limb
    t = pyproj.Transformer.from_crs("EPSG:4326", "+proj=geos +h=35786400 +sweep=y +ellps=WGS84", always_xy=True)
    ex, ey = t.transform(lon, lat)
    ok = np.isfinite(x)
    assert np.allclose(x[ok] * 35786400, ex[ok], atol=1e-3) and np.allclose(y[ok] * 35786400, ey[ok], atol=1e-3)
    lo, la = fcirgb.scan_to_lonlat(x, y)
    assert np.allclose(lo[ok], lon[ok]) and np.allclose(la[ok], lat[ok])
    assert fcirgb.lonlat_to_scan(0.0, 0.0) == (0.0, 0.0)
    assert all(np.isnan(fcirgb.scan_to_lonlat(0.2, 0.0)))
    x9, _ = fcirgb.lonlat_to_scan(9.5, 0.0, lon0=9.5)
    assert abs(x9) < 1e-12


# ---- files, errors, threads -----------------------------------------------------------
def test_render_to_files(slots, tmp_path):
    out = fcirgb.render_to_files("dust,ir_105", slots, out_dir=tmp_path / "o", format="tif", res=20,
                                 verbose=False)
    assert len(out) == 4 and all(p.exists() and p.suffix == ".tif" for p in out)
    with pytest.raises(fcirgb.FcirgbError, match="exists"):
        fcirgb.render_to_files("dust", slots, out_dir=tmp_path / "o", format="tif", res=20, verbose=False)
    gif = fcirgb.render_to_files("dust", slots, out_dir=tmp_path / "g", res=20, animation="gif",
                                 frames=False, verbose=False)
    assert [p.suffix for p in gif] == [".gif"]


def test_errors_are_fcirgb_errors(slots):
    assert issubclass(fcirgb.FcirgbError, Exception)
    for kw in ({"proj": "utm"}, {"res": 0}, {"bbox": (10, 0, 0, 10)}, {"coastlines": "puce"},
               {"twilight": (90, 80)}, {"max_pixels": 10}):
        with pytest.raises(fcirgb.FcirgbError):
            fcirgb.render("dust", slots / "a", **kw)
    with pytest.raises(fcirgb.FcirgbError, match="unknown composite"):
        fcirgb.render("dusty", slots / "a")


def test_sun_needs_the_slot_time(slots, tmp_path):
    import shutil

    # Renamed files carry no time, so --sunz / --night cannot place the sun.
    for k, f in enumerate(fcirgb.find_slots(slots / "a")[0].files):
        shutil.copy(f, tmp_path / f"chunk{k}.nc")
    with pytest.raises(fcirgb.FcirgbError, match="need the slot time"):
        fcirgb.render("natural_color", tmp_path, sunz=True, res=20)
    assert fcirgb.render("natural_color", tmp_path, res=20).slot == "unknown"


def test_threads_option_and_concurrent_calls(slots):
    ref = fcirgb.render("dust", slots / "a", res=10)["dust"].data
    assert np.array_equal(fcirgb.render("dust", slots / "a", res=10, threads=1)["dust"].data, ref)
    results, errors = [], []

    def work():
        try:
            results.append(fcirgb.render("dust", slots / "a", res=10, threads=2)["dust"].data)
        except Exception as e:  # pragma: no cover
            errors.append(e)

    th = [threading.Thread(target=work) for _ in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errors and len(results) == 4 and all(np.array_equal(r, ref) for r in results)


def test_xarray(slots):
    pytest.importorskip("xarray")
    sc = fcirgb.render("dust,ir_105", slots / "a", res=20)
    da = sc["dust"].to_xarray()
    assert da.dims == ("y", "x", "band") and da.attrs["crs"] == "EPSG:3857"
    ch = sc["ir_105"].to_xarray()
    assert ch.dims == ("y", "x") and ch.attrs["units"] == "brightness temperature K"
    assert float(ch.x[0]) == pytest.approx(sc.grid.x()[0])


def test_console_entry_point(capsys):
    assert fcirgb.main(["recipes"]) == 0
    assert fcirgb.main(["render"]) == 1


def test_rowcol_inverts_lonlat(slots):
    for proj, kw in (("merc", {"res": 20}), ("latlon", {"res": "0.5deg"}), ("geos", {"res": 20})):
        g = fcirgb.render("dust", slots / "a", proj=proj, **kw).grid
        lon, lat = g.lonlat()
        rows, cols = np.mgrid[0 : g.height : 7, 0 : g.width : 7]
        r, c = g.rowcol(lon[rows, cols], lat[rows, cols])
        ok = np.isfinite(lon[rows, cols])
        assert np.array_equal(r[ok], rows[ok]) and np.array_equal(c[ok], cols[ok]), proj
        assert (r[~ok] == -1).all()
    g = fcirgb.render("dust", slots / "a", res=20).grid
    assert g.rowcol(0.0, 0.0) != (-1, -1)
    assert g.rowcol(170.0, 0.0) == (-1, -1)

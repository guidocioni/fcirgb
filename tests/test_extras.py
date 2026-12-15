"""Overlays (coastlines, borders, grid, custom lines, label), animations and HRFI input."""
import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image
from pyproj import Transformer

import reference as ref
from synth_fci import H, make_slot

rasterio = pytest.importorskip("rasterio")
N = 60


def one(d, ext):
    files = sorted(d.glob(f"*{ext}"))
    assert len(files) == 1, files
    return files[0]


@pytest.fixture(scope="module")
def slot(tmp_path_factory):
    d = tmp_path_factory.mktemp("slot")
    make_slot(d, start="20260620120000", n=N)
    return d


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """FDHSI and HRFI files of the same slot in one folder."""
    d = tmp_path_factory.mktemp("mixed")
    fd = make_slot(d, start="20260620120000", n=N)
    hr = make_slot(d, start="20260620120000", n=N, hrfi=True, trail=False)
    return d, fd, hr


# ----------------------------------------------------------------- overlays ----
CRS = {
    "merc": "EPSG:3857",
    "latlon": "EPSG:4326",
    "geos": "+proj=geos +h=35786400 +a=6378137 +rf=298.257223563 +lon_0=0 +sweep=y",
}


@pytest.mark.parametrize("proj", ["merc", "latlon", "geos"])
def test_custom_line_lands_on_the_right_pixels(run, tmp_path, slot, proj):
    # A line along 10N from 20W to 20E, densified.
    lons = np.linspace(-20, 20, 81)
    gj = {"type": "LineString", "coordinates": [[float(x), 10.0] for x in lons]}
    f = tmp_path / "line.geojson"
    f.write_text(json.dumps(gj))
    out = tmp_path / "o"
    res = {"merc": ["--res", "25"], "latlon": ["--res", "0.25deg"], "geos": ["--res", "native"]}[proj]
    run("render", "dust", slot, "-o", out, "--proj", proj, "--bbox=-30,-20,30,30", *res,
        "--lines", f, "--lines-color", "#ff00ff", "--line-width", "3", "--format", "tif")
    with rasterio.open(one(out, ".tif")) as ds:
        a = ds.read()
        to = Transformer.from_crs("EPSG:4326", CRS[proj], always_xy=True)
        for lon in (-15.0, -5.0, 0.0, 7.5, 15.0):
            x, y = to.transform(lon, 10.0)
            r, c = ds.index(x, y)
            assert tuple(a[:3, r, c]) == (255, 0, 255), (proj, lon, r, c)
        # far from the line: untouched
        x, y = to.transform(0.0, -15.0)
        r, c = ds.index(x, y)
        assert tuple(a[:3, r, c]) != (255, 0, 255)


def test_coastlines_borders_grid_and_label_change_the_image(run, tmp_path, slot):
    base = tmp_path / "b"
    run("render", "dust", slot, "-o", base, "--bbox=-20,20,40,60", "--res", "10")
    img0 = np.asarray(Image.open(one(base, ".png"))).astype(int)
    for flag in ("--coastlines", "--borders=red", "--grid=5", "--label"):
        o = tmp_path / flag.strip("-").split("=")[0]
        run("render", "dust", slot, "-o", o, "--bbox=-20,20,40,60", "--res", "10", flag)
        img = np.asarray(Image.open(one(o, ".png"))).astype(int)
        changed = (np.abs(img - img0).sum(-1) > 0).mean()
        assert 0.001 < changed < 0.25, (flag, changed)
    lab = np.asarray(Image.open(one(tmp_path / "label", ".png"))).astype(int)
    h = lab.shape[0]
    assert (np.abs(lab - img0).sum(-1) > 0)[h - 40 :, :200].any()  # bottom-left box
    assert not (np.abs(lab - img0).sum(-1) > 0)[: h // 2].any()


def test_overlay_detail_switch_and_bad_colour(run, tmp_path, slot):
    a, b = tmp_path / "a", tmp_path / "b"
    run("render", "dust", slot, "-o", a, "--bbox=0,35,30,50", "--res", "5", "--coastlines", "--overlay-detail", "50m")
    run("render", "dust", slot, "-o", b, "--bbox=0,35,30,50", "--res", "5", "--coastlines", "--overlay-detail", "10m")
    assert not np.array_equal(np.asarray(Image.open(one(a, ".png"))), np.asarray(Image.open(one(b, ".png"))))
    r = run("render", "dust", slot, "-o", tmp_path / "c", "--coastlines=chartreuse-ish", check=False)
    assert r.returncode != 0 and "colour" in r.stderr


# ----------------------------------------------------------------- animation ----
@pytest.fixture(scope="module")
def series(tmp_path_factory):
    d = tmp_path_factory.mktemp("series")
    for k, t in enumerate(["20260620060000", "20260620090000", "20260620120000"]):
        make_slot(d / f"s{k}", start=t, cycle=37 + 18 * k, n=N)
    return d


def test_gif_has_one_frame_per_slot(run, tmp_path, series):
    out = tmp_path / "o"
    run("render", "natural_color,dust", series, "-o", out, "--night", "dust", "--gif", "--fps", "5", "--label", "--res", "20")
    gifs = sorted(out.glob("*.gif"))
    assert [g.name for g in gifs] == [
        "dust_20260620T060000_20260620T120000.gif",
        "natural_color+dust_20260620T060000_20260620T120000.gif",
    ]
    assert len(list(out.glob("*.png"))) == 6
    im = Image.open(gifs[0])
    assert im.n_frames == 3 and im.info["duration"] == 200 and im.info.get("loop") == 0
    frames = []
    for k in range(3):
        im.seek(k)
        frames.append(np.asarray(im.convert("RGB")))
    assert not np.array_equal(frames[0], frames[2])  # time label differs at least


def test_mp4_and_no_frames(run, tmp_path, series):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg not installed")
    out = tmp_path / "o"
    run("render", "dust", series, "-o", out, "--mp4", "--no-frames", "--proj", "geos", "--fps", "2")
    assert not list(out.glob("*.png"))
    mp4 = one(out, ".mp4")
    p = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames,width,height,codec_name",
                        "-of", "json", str(mp4)], capture_output=True, text=True, check=True)
    st = json.loads(p.stdout)["streams"][0]
    assert st["codec_name"] == "h264" and int(st["nb_read_frames"]) == 3
    assert (st["width"], st["height"]) == (N, N)
    r = run("render", "dust", series, "-o", out, "--no-frames", check=False)
    assert r.returncode != 0 and "--gif" in r.stderr


# ----------------------------------------------------------------- HRFI ----
def test_hrfi_channel_is_read_at_500m(run, tmp_path, mixed):
    d, _, hr = mixed
    out = tmp_path / "o"
    r = run("render", "vis_06", d, "-o", out, "--proj", "geos", "--format", "tif")
    assert "HRFI: vis_06" in r.stderr
    t = hr.channels["vis_06"]
    with rasterio.open(one(out, ".tif")) as ds:
        v = ds.read(1)
        assert v.shape == (4 * N, 4 * N)
        assert ds.transform.a == pytest.approx(t.dx * H)
    assert np.array_equal(np.isnan(v), np.isnan(t.values))
    np.testing.assert_allclose(v, t.values, atol=1e-3)


def test_hrfi_preferred_per_channel_and_no_hrfi(run, tmp_path, mixed):
    d, fd, hr = mixed
    o1, o2 = tmp_path / "a", tmp_path / "b"
    r = run("render", "dust", d, "-o", o1, "--proj", "geos")
    assert "HRFI: ir_105" in r.stderr  # ir_105 at 1 km (HRFI) mixed with ir_123/ir_87 at 2 km (FDHSI)
    assert Image.open(one(o1, ".png")).size == (2 * N, 2 * N)
    r = run("render", "dust", d, "-o", o2, "--proj", "geos", "--no-hrfi")
    assert "HRFI" not in r.stderr
    assert Image.open(one(o2, ".png")).size == (N, N)


def test_hrfi_latlon_matches_reference(run, tmp_path, mixed):
    d, _, hr = mixed
    out = tmp_path / "o"
    run("render", "ir_105", d, "-o", out, "--proj", "latlon", "--bbox=-30,-30,30,30", "--res", "0.5deg", "--format", "tif")
    with rasterio.open(one(out, ".tif")) as ds:
        a, tr = ds.read(1), ds.transform
    xs = tr.c + (np.arange(a.shape[1]) + 0.5) * tr.a
    ys = tr.f + (np.arange(a.shape[0]) + 0.5) * tr.e
    lon, lat = np.meshgrid(xs, ys)
    x, y = Transformer.from_crs("EPSG:4326", CRS["geos"], always_xy=True).transform(lon, lat)
    expect = ref.nearest(hr.channels["ir_105"], x / H, y / H)
    both = np.isfinite(expect) & np.isfinite(a)
    assert both.mean() > 0.95
    np.testing.assert_allclose(a[both], expect[both], atol=1e-3)


def test_info_lists_hrfi_groups(run, mixed):
    d, _, hr = mixed
    body = [f for f in hr.files if "BODY" in f.name][0]
    out = run("info", body).stdout
    assert "vis_06_hr" in out and "ir_105_hr" in out


def test_crop_never_changes_pixels(run, tmp_path, mixed):
    d, *_ = mixed
    for opts in (["--bbox=5,10,35,40", "--res", "8", "--resample", "bilinear"],
                 ["--proj", "geos", "--bbox=-20,-20,0,10"],
                 ["--proj", "latlon", "--bbox=-50,-10,-20,20", "--res", "0.2deg"]):
        a, b = tmp_path / "a", tmp_path / "b"
        run("render", "dust,natural_color", d, "-o", a, *opts, "--overwrite")
        run("render", "dust,natural_color", d, "-o", b, *opts, "--no-crop", "--overwrite")
        for pa in sorted(a.glob("*.png")):
            assert np.array_equal(np.asarray(Image.open(pa)), np.asarray(Image.open(b / pa.name))), (opts, pa.name)

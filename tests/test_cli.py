import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pyproj import Transformer

import reference as ref
from synth_fci import A, H, RF, make_slot

BBOX = "-30,-30,30,30"


def pngs(d):
    return sorted(Path(d).glob("*.png"))


def read(path):
    img = Image.open(path)
    return img, np.asarray(img.convert("RGBA")).astype(float)


def bounds_of(img):
    return [float(v) for v in img.text["fcirgb:bounds"].split(",")]


# ---------------------------------------------------------------- projection ----
GEOS = f"+proj=geos +h={H} +a={A} +rf={RF} +lon_0=0 +sweep=y +units=m +no_defs"


@pytest.mark.parametrize("lon,lat", [(0, 0), (23.7, 40.6), (-45, -30), (60, 10), (-70, 5), (10, 70), (35, -50)])
def test_project_forward_matches_pyproj(run, lon, lat):
    out = json.loads(run("project", "--lon", lon, "--lat", lat).stdout)
    xm, ym = Transformer.from_crs("EPSG:4326", GEOS, always_xy=True).transform(lon, lat)
    assert out["visible"]
    assert out["x"] == pytest.approx(xm / H, abs=1e-9)
    assert out["y"] == pytest.approx(ym / H, abs=1e-9)


@pytest.mark.parametrize("x,y", [(0.0, 0.0), (0.05, 0.02), (-0.1, 0.08), (0.12, -0.07)])
def test_project_inverse_matches_pyproj(run, x, y):
    out = json.loads(run("project", "--x", x, "--y", y).stdout)
    lon, lat = Transformer.from_crs(GEOS, "EPSG:4326", always_xy=True).transform(x * H, y * H)
    assert out["lon"] == pytest.approx(lon, abs=1e-7)
    assert out["lat"] == pytest.approx(lat, abs=1e-7)


def test_project_invisible_and_off_earth(run):
    assert json.loads(run("project", "--lon", 150, "--lat", 0).stdout) == {"visible": False}
    assert json.loads(run("project", "--x", 0.2, "--y", 0).stdout) == {"visible": False}


def test_project_needs_complete_args(run):
    assert run("project", "--lon", 10, check=False).returncode != 0


# ------------------------------------------------------------------ misc CLI ----
def test_recipes_listing(run):
    out = run("recipes").stdout
    for name in ("dust", "ash", "fog", "airmass", "night_microphysics", "natural_color", "24h_microphysics", "overshooting_tops", "fire_temperature", "snow", "true_color"):
        assert name in out


def test_info_lists_channels(run, tmp_path):
    t = make_slot(tmp_path / "in", n=40)
    out = run("info", t.files[0]).stdout
    assert "ir_105" in out and "vis_06" in out and "h=35786400" in out


def test_unknown_composite_fails_with_hint(run, tmp_path):
    t = make_slot(tmp_path / "in", n=40)
    r = run("render", "rainbow", tmp_path / "in", "-o", tmp_path / "o", check=False)
    assert r.returncode != 0 and "available" in r.stderr


def test_bad_bbox_and_missing_input(run, tmp_path):
    t = make_slot(tmp_path / "in", n=40)
    assert run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--bbox", "1,2,3", check=False).returncode != 0
    assert run("render", "dust", tmp_path / "nope", "-o", tmp_path / "o", check=False).returncode != 0


def test_missing_channel_is_reported(run, tmp_path):
    make_slot(tmp_path / "in", n=40, channels=["ir_105", "ir_123"])  # no ir_87
    r = run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", check=False)
    assert r.returncode != 0 and "ir_87" in r.stderr


def test_max_pixels_guard(run, tmp_path):
    make_slot(tmp_path / "in", n=40)
    r = run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--res", "1", "--max-pixels", "1000", check=False)
    assert r.returncode != 0 and "max-pixels" in r.stderr


def test_overwrite_protection(run, tmp_path):
    make_slot(tmp_path / "in", n=40)
    args = ("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--bbox", BBOX, "--res", "100")
    run(*args)
    assert run(*args, check=False).returncode != 0
    run(*args, "--overwrite")


# ------------------------------------------------------------------ rendering ---
def test_png_metadata_and_naming(run, tmp_path):
    make_slot(tmp_path / "in", n=60)
    run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--bbox", BBOX, "--res", "50")
    (p,) = pngs(tmp_path / "o")
    assert p.name.startswith("001_dust_20260620T120000_")
    img, _ = read(p)
    assert img.mode == "RGBA"
    assert img.text["fcirgb:crs"] == "EPSG:3857"
    assert img.text["fcirgb:composite"] == "dust"
    w, s, e, n = bounds_of(img)
    assert w == pytest.approx(-30, abs=1e-4) and n == pytest.approx(30, abs=1e-4)
    assert e >= 29.9 and s <= -29.9
    assert f"_{w:.4f}_{s:.4f}_{e:.4f}_{n:.4f}.png" in p.name


def test_custom_name_template(run, tmp_path):
    make_slot(tmp_path / "in", n=40)
    run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--bbox", BBOX, "--res", "100",
        "--name-template", "{composite}-{timestamp}.png")
    assert [p.name for p in pngs(tmp_path / "o")] == ["dust-20260620T120000.png"]


@pytest.mark.parametrize("composite", ["dust", "airmass", "natural_color", "snow", "true_color"])
@pytest.mark.parametrize("row_base,y_ascending", [(1, False), (0, False), (1, True)])
def test_render_matches_independent_reference(run, tmp_path, composite, row_base, y_ascending):
    """Exercises 0/1-based chunk rows, north-up and south-up storage, 1 km + 2 km channels,
    packed ints, fill values, TRAIL chunk skipping, and the full geos->mercator maths vs pyproj."""
    truth = make_slot(tmp_path / "in", n=120, row_base=row_base, y_ascending=y_ascending)
    run("render", composite, tmp_path / "in", "-o", tmp_path / "o", "--bbox", BBOX, "--res", "40")
    (p,) = pngs(tmp_path / "o")
    img, got = read(p)
    w, h = img.size
    exp, ok = ref.render(truth, composite, bounds_of(img), w, h)

    assert ok.sum() > 0.3 * w * h, "test geometry should cover a big part of the image"
    alpha_agree = ((got[..., 3] > 0) == ok).mean()
    assert alpha_agree > 0.995, f"alpha mask agreement {alpha_agree:.4f}"

    both = ok & (got[..., 3] > 0)
    diff = np.abs(got[..., :3] - exp[..., :3])[both]  # (n, 3)
    exact = (diff <= 1).all(axis=1).mean()
    assert exact > 0.99, f"{exact:.4f} of pixels within 1 level"
    assert diff.max() < 40  # rare nearest-neighbour tie flips only


def test_fill_patch_becomes_transparent(run, tmp_path):
    make_slot(tmp_path / "in", n=120)
    run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--bbox", "-10,-10,10,10", "--res", "10")
    img, got = read(pngs(tmp_path / "o")[0])
    h, w = got.shape[:2]
    assert got[h // 2, w // 2, 3] == 0, "centre pixel sits in the _FillValue patch"
    assert got[h // 4, w // 4, 3] == 255


def test_bilinear_close_to_nearest_on_smooth_field(run, tmp_path):
    make_slot(tmp_path / "in", n=120, fill_patch=False)
    for mode in ("nearest", "bilinear"):
        run("render", "dust", tmp_path / "in", "-o", tmp_path / mode, "--bbox", BBOX, "--res", "40", "--resample", mode)
    _, a = read(pngs(tmp_path / "nearest")[0])
    _, b = read(pngs(tmp_path / "bilinear")[0])
    both = (a[..., 3] > 0) & (b[..., 3] > 0)
    assert np.abs(a[..., :3] - b[..., :3])[both].mean() < 2.0


def test_off_disk_region_is_fully_transparent(run, tmp_path):
    make_slot(tmp_path / "in", n=60)
    run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--bbox", "100,-10,120,10", "--res", "50")
    _, got = read(pngs(tmp_path / "o")[0])
    assert (got[..., 3] == 0).all()


def test_multiple_slots_are_sequenced_chronologically(run, tmp_path):
    d = tmp_path / "in"
    make_slot(d, start="20260620121000", cycle=73, n=40)
    make_slot(d, start="20260620120000", cycle=72, n=40)
    make_slot(d, start="20260620122000", cycle=74, n=40)
    run("render", "dust", d, "-o", tmp_path / "o", "--bbox", BBOX, "--res", "100")
    names = [p.name for p in pngs(tmp_path / "o")]
    assert len(names) == 3
    assert [n.split("_")[0] for n in names] == ["001", "002", "003"]
    assert [n.split("_")[2] for n in names] == ["20260620T120000", "20260620T121000", "20260620T122000"]


def test_partial_slot_renders_with_gaps(run, tmp_path):
    """Only some chunks present (e.g. interrupted download): renders, missing rows are transparent."""
    truth = make_slot(tmp_path / "in", n=120, nchunks=4, trail=False)
    for f in truth.files[2:]:  # drop the two southern chunks
        f.unlink()
    run("render", "dust", tmp_path / "in", "-o", tmp_path / "o", "--bbox", "-10,-30,10,30", "--res", "40")
    _, got = read(pngs(tmp_path / "o")[0])
    h = got.shape[0]
    assert (got[: h // 3, :, 3] > 0).any()
    assert (got[2 * h // 3 :, :, 3] == 0).all()


def test_multi_composite_single_call_matches_separate_calls(run, tmp_path):
    make_slot(tmp_path / "in", n=60)
    common = ("--bbox", BBOX, "--res", "50", "--name-template", "{seq}_{composite}.png", "--seq-width", "1", "--seq-start", "5")
    r = run("render", "dust,airmass", tmp_path / "in", "-o", tmp_path / "multi", *common)
    assert [p.name for p in pngs(tmp_path / "multi")] == ["5_dust.png", "6_airmass.png"]
    assert r.stderr.count("read ") == 1, "channels must be read once for all composites"
    for comp in ("dust", "airmass"):
        run("render", comp, tmp_path / "in", "-o", tmp_path / "single_" + comp if False else tmp_path / f"single_{comp}",
            "--bbox", BBOX, "--res", "50", "--name-template", "x.png")
        a = np.asarray(Image.open(tmp_path / "multi" / ("5_dust.png" if comp == "dust" else "6_airmass.png")))
        b = np.asarray(Image.open(tmp_path / f"single_{comp}" / "x.png"))
        assert (a == b).all()


def test_multi_composite_unknown_name_fails(run, tmp_path):
    make_slot(tmp_path / "in", n=40)
    r = run("render", "dust,nope", tmp_path / "in", "-o", tmp_path / "o", check=False)
    assert r.returncode != 0 and "unknown composite" in r.stderr

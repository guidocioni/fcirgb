# fcirgb from Python (PyO3)

The same Rust engine as the `fcirgb` command, as a Python module. You get:

- **NumPy arrays in memory**: composites as `uint8 (H, W, 4)` RGBA, channels as calibrated `float32 (H, W)` (K or %), with the georeferencing (CRS, geotransform, lon/lat of every pixel).
- **File output** identical to the CLI (PNG, GeoTIFF, GIF, MP4), from a Python call.
- **The `fcirgb` command** itself, installed by `pip`.
- Fast scan-angle ⇄ lon/lat conversion on NumPy arrays.

Nothing is reimplemented in Python: every call goes into the Rust code. A product rendered from Python is pixel-identical to the CLI's file for the same options (the test suite checks this).

```python
import fcirgb

scene = fcirgb.render("dust,ir_105", "path/to/slot", bbox=(10, 30, 45, 50), res=2)
scene["dust"].data        # uint8  (H, W, 4)  RGBA, alpha 0 = no data
scene["ir_105"].data      # float32 (H, W)    brightness temperature in K, NaN = no data
scene.grid.crs            # 'EPSG:3857'
```

Download the html and see the full showcase: https://zenodo.org/records/25285206

---

## Contents

1. [How it is put together](#1-how-it-is-put-together)
2. [Install](#2-install)
3. [Quick start](#3-quick-start)
4. [API reference](#4-api-reference)
5. [Examples](#5-examples)
6. [Threads, GIL, memory](#6-threads-gil-memory)
7. [Development workflow](#7-development-workflow)
8. [Building wheels and publishing to PyPI](#8-building-wheels-and-publishing-to-pypi)
9. [Troubleshooting](#9-troubleshooting)
10. [What changed in the Rust code](#10-what-changed-in-the-rust-code)

---

## 1. How it is put together

```
fcirgb/
├── Cargo.toml            [lib] crate-type = ["rlib", "cdylib"], feature "python", profile "release-python"
├── pyproject.toml        maturin build backend: how pip builds the Python package
├── build.rs              unchanged (HDF5 version detection)
├── src/
│   ├── lib.rs            ALL the engine code (was main.rs); one public item: cli_main()
│   ├── main.rs           the `fcirgb` binary: 3 lines, calls fcirgb::cli_main()
│   └── python.rs         PyO3 bindings → native module fcirgb._fcirgb (only with --features python)
├── python/fcirgb/
│   ├── __init__.py       the Python API: keyword arguments, docstrings, dataclasses
│   ├── _fcirgb.pyi       type stubs for the native module
│   └── py.typed          "this package has type hints" marker (PEP 561)
├── tests/test_python.py  tests of the Python module (skipped when it is not installed)
└── .github/workflows/python-wheels.yml   wheels for Linux/macOS + PyPI upload (draft)
```

The layers, top to bottom:

```
 your Python code
      │  fcirgb.render("dust", "./slot", bbox=(...), coastlines=True)
      ▼
 python/fcirgb/__init__.py      turns keyword arguments into the CLI option list
      │  ["dust", "./slot", "--bbox=...", "--coastlines", ...]
      ▼
 src/python.rs  (_fcirgb)       releases the GIL, takes the HDF5 lock
      │
      ▼
 src/lib.rs                     parse_render_args() → load_slot() → render_many() → overlays
      │                         (exactly the code the CLI runs)
      ▼
 NumPy arrays (no copy: the Rust Vec becomes the array buffer)
```

Why the options go through the CLI parser: option parsing and checking (`parse_render_args`) then exist exactly once. A new CLI option needs one line in `_common_args()` in `__init__.py` to reach Python, and an error message is the same everywhere.

**Two independent builds from one source tree.**

| | Command | Needs Python? | Output |
|---|---|---|---|
| CLI | `cargo build --release` / `cargo install --path .` | no | `target/release/fcirgb` |
| Python module | `maturin develop` / `pip install .` | yes | `fcirgb` package in your virtualenv |

`cargo build` never touches PyO3: the bindings are behind the `python` Cargo feature, which only maturin turns on (`[tool.maturin] features` in pyproject.toml).

---

## 2. Install

### 2.1 What you need

| | Why | How |
|---|---|---|
| Rust ≥ 1.85 | compiles the engine | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` |
| HDF5 dev library | reads the .nc files | `sudo apt install libhdf5-dev pkg-config` (or `--features python,static`, §2.4) |
| Python ≥ 3.9 + venv | the module | `sudo apt install python3-venv` |
| maturin | builds the extension | `pip install maturin` (pip installs it for you with `pip install .`) |

Linux and macOS only: the reader uses `pread()`. Windows is not supported (WSL works).

### 2.2 Install into a virtualenv (users)

```bash
git clone https://github.com/mixstam1821/fcirgb.git && cd fcirgb
python3 -m venv .venv && source .venv/bin/activate
pip install .                      # builds the Rust code (about 1 min) and installs the package
python -c "import fcirgb; print(fcirgb.__version__)"
fcirgb --version                   # pip also installed the command
```

Straight from GitHub, without cloning:

```bash
pip install "git+https://github.com/mixstam1821/fcirgb.git"
```

From a wheel (built by you or by CI, §8):

```bash
pip install fcirgb-0.7.0-cp39-abi3-manylinux_2_28_x86_64.whl
```

Once published on PyPI: `pip install fcirgb`. The wheels have HDF5 built in, so users need nothing else.

### 2.3 Install for development (you)

```bash
cd fcirgb
python3 -m venv .venv && source .venv/bin/activate
pip install maturin numpy pytest
maturin develop                    # build + install in editable mode
```

`maturin develop` builds with the `release-python` profile from pyproject.toml: optimised, with LTO. Do **not** add `--release`; that switches to the plain `release` profile, where a Rust panic aborts the whole Python process instead of raising an exception.

After changing Rust code: run `maturin develop` again. After changing only `python/fcirgb/*.py`: nothing to do (editable install).

### 2.4 Without a system HDF5

```bash
pip install cmake                   # HDF5's build needs cmake
maturin develop --features python,static   # builds HDF5 from source; first build takes a few minutes
# or
pip install . --config-settings=build-args="--features python,static"
```

### 2.5 HDF5 from conda or a custom location

```bash
HDF5_DIR=$CONDA_PREFIX maturin develop
HDF5_DIR=/opt/hdf5 pip install .
```

### 2.6 Jupyter

Install into the same environment as the kernel (`pip install .` with that environment active, or `%pip install /path/to/fcirgb` in a cell), then restart the kernel.

---

## 3. Quick start

```python
import fcirgb
import matplotlib.pyplot as plt

slot = "data/W_XX-EUMETSAT-..._20261207115000_..."   # a folder with one slot's .nc files

scene = fcirgb.render("airmass", slot, bbox=(-10, 30, 40, 60), res=3, coastlines=True)
print(scene.grid.shape, scene.grid.crs, scene.stats["chunks"])

plt.imshow(scene["airmass"].data, extent=scene.grid.imshow_extent)
plt.title(f"airmass {scene.timestamp}")
plt.show()
```

Several products in one call share the reading, the projection and the sampling, as in the CLI:

```python
scene = fcirgb.render("dust,ash,ir_105,wv_63", slot)
for name, product in scene.items():
    print(name, product.data.dtype, product.data.shape, product.units)
```

Writing files instead, exactly like `fcirgb render`:

```python
paths = fcirgb.render_to_files("dust,airmass", "archive/", out_dir="out",
                               coastlines=True, label=True, animation="gif", res=8)
```

---

## 4. API reference

Everything is available as `fcirgb.<name>`. Every error is raised as **`fcirgb.FcirgbError`** (an `Exception`), with the same message the CLI prints.

### 4.1 `render(what, inputs, *, slot=None, verbose=False, **options) -> Scene`

Renders **one slot** into memory.

| Argument | Meaning |
|---|---|
| `what` | `"dust"`, `"dust,airmass"`, `["natural_color", "ir_105"]`: composites (`fcirgb.recipes()`) and/or channels (`fcirgb.CHANNELS`) |
| `inputs` | a folder, a `.nc` file, or a list of them (`str` or `pathlib.Path`); folders are searched recursively |
| `slot` | which slot when `inputs` hold several: index (`0`, `-1`), timestamp (`"20261207T115000"` or `"20261207115000"`) or a `Slot` from `find_slots()`. If omitted and there are several slots, `FcirgbError` lists them. |
| `verbose` | print the CLI's progress lines and notes on stderr (default off) |
| `**options` | the render options below |

**Render options** (shared by `render`, `iter_render` and `render_to_files`):

| Keyword | CLI | Values | Default |
|---|---|---|---|
| `proj` | `--proj` | `"merc"`, `"latlon"`, `"geos"` | `"merc"` |
| `bbox` | `--bbox` | `(west, south, east, north)` in degrees | `(-75, -65, 75, 65)`; geos: full disk |
| `res` | `--res` | number = km (`4`, `2.5`), or `"2.5km"`, `"0.05deg"`, `"native"` (geos) | 4 km; geos: `"native"` |
| `resample` | `--resample` | `"nearest"`, `"bilinear"` | `"nearest"` |
| `sunz` | `--sunz` | `True` = solar-zenith correction of VIS/NIR | `False` |
| `night` | `--night` | composite to blend in on the night side, e.g. `"night_microphysics"` | `None` |
| `twilight` | `--twilight` | `(lo, hi)` solar zenith angles in degrees | `(85, 88)` |
| `coastlines` | `--coastlines` | `True` (yellow) or a colour | `False` |
| `borders` | `--borders` | `True` (white) or a colour | `False` |
| `grid` | `--grid` | `True` (every 10°) or the step in degrees | `False` |
| `grid_color` | `--grid-color` | colour | light grey |
| `lines` | `--lines` | GeoJSON path, or a list of paths | `None` |
| `lines_color` | `--lines-color` | colour | cyan |
| `line_width` | `--line-width` | pixels | `1` |
| `overlay_detail` | `--overlay-detail` | `"50m"`, `"10m"` | auto |
| `label` | `--label` | `True` (default text) or a template with `{composite}` `{time}` `{timestamp}` | `False` |
| `label_color` | `--label-color` | colour | black |
| `hrfi` | `--no-hrfi` | `False` = ignore HRFI files | `True` |
| `flip_x` | `--no-flip-x` | `False` = don't mirror x (real FCI files need `True`) | `True` |
| `crop` | `--no-crop` | `False` = read the full disk (debugging) | `True` |
| `max_pixels` | `--max-pixels` | refuse larger outputs | 150 000 000 |
| `threads` | `--threads` | worker threads for this call | all cores |

Colours: a name (`"yellow"`, `"white"`, `"black"`, `"red"`, `"green"`, `"blue"`, `"cyan"`, `"magenta"`, `"orange"`, `"grey"`), `"#RRGGBB"`, `"#RRGGBBAA"`, or a tuple `(r, g, b)` / `(r, g, b, a)` with 0–255.

Overlays are drawn into the RGBA arrays, just as in the files. They are never drawn on channel data.

### 4.2 `iter_render(what, inputs, **kwargs) -> Iterator[Scene]`

Renders every slot in `inputs`, in time order, one at a time (only one slot in memory). Same keywords as `render` (without `slot`).

### 4.3 `render_to_files(what, inputs, *, out_dir="fcirgb_out", ..., **options) -> list[Path]`

Exactly `fcirgb render`: all slots, the same file names and metadata. Returns the paths written (images, then animations). The render options above, plus:

| Keyword | CLI | Default |
|---|---|---|
| `out_dir` | `-o` | `"fcirgb_out"` |
| `format` | `--format` | `"png"` (`"tif"` for GeoTIFF; channels need `"tif"`) |
| `world_file` | `--world-file` | `False` |
| `compress` | `--compress` | `"fast"` (`"default"`, `"best"`) |
| `name_template` | `--name-template` | CLI default |
| `seq_start`, `seq_width` | `--seq-start`, `--seq-width` | 1, 3 |
| `overwrite` | `--overwrite` | `False` |
| `animation` | `--gif` / `--mp4` | `None`, `"gif"` or `"mp4"` |
| `fps` | `--fps` | 4 |
| `frames` | `--no-frames` | `True` (`False` = only the animation) |
| `verbose` | | `True` here (progress on stderr) |

### 4.4 Result objects

**`Scene`** (one slot, one grid). It behaves like a read-only `dict` of products: `scene["dust"]`, `list(scene)`, `scene.items()`, `"dust" in scene`.

| Attribute | |
|---|---|
| `slot` | slot key, e.g. `"20261207_0070"` |
| `start` | `"YYYYMMDDhhmmss"` from the file names, or `None` |
| `timestamp` | `"YYYYMMDDThhmmss"` (as in file names) |
| `grid` | `GridInfo` |
| `stats` | read statistics: `meta_s`, `data_s`, `chunks`, `direct`, `fallback`, `skipped`, `compressed_bytes`, `hrfi` |

**`Product`**

| Attribute / method | |
|---|---|
| `name` | `"dust"`, `"natural_color+night_microphysics"`, `"ir_105"` |
| `data` | RGB: `uint8 (H, W, 4)`; channel: `float32 (H, W)`. Row 0 is north (geos: top of the disk). |
| `units` | channels: `"brightness temperature K"` / `"reflectance %"`; RGB: `None` |
| `is_rgb` | `True` for composites |
| `valid` | `bool (H, W)`: alpha > 0, or not NaN |
| `grid`, `timestamp` | as in the scene |
| `to_xarray()` | `xarray.DataArray` with `x`/`y` coordinates (CRS units) and `crs` in `attrs` (needs `pip install xarray`) |

**`GridInfo`**

| Attribute / method | |
|---|---|
| `proj` | `"merc"`, `"latlon"`, `"geos"` |
| `crs` | `"EPSG:3857"`, `"EPSG:4326"`, or `"+proj=geos +h=35786400 ... +sweep=y ..."` |
| `width`, `height`, `shape` | `shape == (height, width)` |
| `geotransform` | GDAL geotransform in CRS units (metres for merc and geos, degrees for latlon) |
| `transform` | the same as an `affine.Affine` (for rasterio/rioxarray) |
| `extent` | `(xmin, ymin, xmax, ymax)` in CRS units |
| `bounds` | `(W, S, E, N)` in degrees; `None` for geos |
| `geos` | `(h, a, b, lon0)` of the satellite projection |
| `imshow_extent` | `(left, right, bottom, top)` for `plt.imshow(extent=...)` |
| `x()`, `y()` | pixel-centre coordinates in CRS units (1-D) |
| `lonlat()` | `(lon, lat)`, two `float64 (H, W)` arrays of pixel centres (geos: NaN off-disk) |
| `rowcol(lon, lat)` | pixel `(row, col)` containing each point; `-1` outside or not visible |

**`Slot`**: `key`, `start`, `timestamp`, `files` (tuple of paths). **`Recipe`**: `name`, `description`, `daytime`, `channels`.

### 4.5 Helpers

| Function | |
|---|---|
| `find_slots(inputs) -> list[Slot]` | slots in files/folders, in time order |
| `recipes() -> list[Recipe]` | all composites |
| `CHANNELS` | the 16 channel names |
| `info(path) -> str` | `fcirgb info`: channels, shapes, storage, read path |
| `lonlat_to_scan(lon, lat, lon0=0.0, *, h=None, a=None, b=None)` | degrees → scan angles in radians (east/north positive); scalars or broadcastable arrays; NaN where not visible |
| `scan_to_lonlat(x, y, lon0=0.0, *, h=None, a=None, b=None)` | scan angles → degrees; NaN off the Earth |
| `main(argv=None) -> int` | the command line; `fcirgb.main(["render", "dust", "./slot"])` |
| `__version__` | the Cargo.toml version |

---

## 5. Examples

### 5.1 Save a PNG yourself (Pillow)

```python
from PIL import Image
Image.fromarray(scene["dust"].data).save("dust.png")   # RGBA, transparent off-disk
```

`render_to_files` additionally writes the georeferencing into the file. Use it when GIS tools must place the image.

### 5.2 Write a GeoTIFF with rasterio

```python
import rasterio

p = scene["ir_105"]
with rasterio.open("ir_105.tif", "w", driver="GTiff", width=p.grid.width, height=p.grid.height,
                   count=1, dtype="float32", crs=p.grid.crs, transform=p.grid.transform,
                   nodata=float("nan"), compress="deflate") as dst:
    dst.write(p.data, 1)
```

### 5.3 xarray / rioxarray

```python
da = scene["ir_105"].to_xarray()
da.sel(x=slice(1.0e6, 2.0e6)).mean()

import rioxarray  # noqa: F401  (pip install rioxarray)
da.rio.write_crs(da.attrs["crs"]).rio.to_raster("ir_105.tif")
```

### 5.4 Value at a point (station, city)

```python
scene = fcirgb.render("ir_105", slot, proj="latlon", bbox=(15, 30, 35, 45), res="0.02deg")
r, c = scene.grid.rowcol(23.73, 37.98)                  # Athens
print(scene["ir_105"].data[r, c], "K")

# many points at once
lons, lats = np.array([23.73, 22.94, 25.13]), np.array([37.98, 40.64, 35.34])
r, c = scene.grid.rowcol(lons, lats)
ok = r >= 0
values = np.full(r.shape, np.nan, np.float32)
values[ok] = scene["ir_105"].data[r[ok], c[ok]]
```

### 5.5 Area statistics with the lon/lat of every pixel

```python
scene = fcirgb.render("ir_105,ir_87", slot, proj="latlon", bbox=(-20, 10, 40, 40), res="0.05deg")
lon, lat = scene.grid.lonlat()
diff = scene["ir_105"].data - scene["ir_87"].data          # split window, K
sahara = (lat > 18) & (lat < 30) & (lon > -10) & (lon < 30)
print("mean IR10.5-IR8.7 over the Sahara:", np.nanmean(diff[sahara]))
```

### 5.6 Time series over an archive

```python
import pandas as pd

rows = []
for sc in fcirgb.iter_render("ir_105", "archive/", proj="latlon", bbox=(20, 35, 30, 42), res="0.05deg"):
    bt = sc["ir_105"].data
    rows.append({"time": pd.to_datetime(sc.start), "mean_bt": np.nanmean(bt),
                 "cold_cloud_frac": np.mean(bt[np.isfinite(bt)] < 230)})
df = pd.DataFrame(rows).set_index("time")
```

### 5.7 Native satellite view with cartopy

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt

scene = fcirgb.render("natural_color", slot, proj="geos", res=6, sunz=True)
h, a, b, lon0 = scene.grid.geos
crs = ccrs.Geostationary(central_longitude=lon0, satellite_height=h, sweep_axis="y",
                         globe=ccrs.Globe(semimajor_axis=a, semiminor_axis=b))
ax = plt.axes(projection=crs)
ax.imshow(scene["natural_color"].data, extent=scene.grid.imshow_extent, transform=crs, origin="upper")
ax.coastlines()
plt.show()
```

### 5.8 Day/night blend with overlays

```python
scene = fcirgb.render("natural_color", slot, sunz=True, night="night_microphysics",
                      coastlines=(255, 255, 0, 180), borders="white", grid=10,
                      label="MTG FCI {composite}\n{time}", label_color="white")
img = scene["natural_color+night_microphysics"].data
```

### 5.9 Animation and frames to files

```python
fcirgb.render_to_files("dust", "archive/", out_dir="anim", res=8, coastlines=True, label=True,
                       animation="mp4", fps=6, frames=False, overwrite=True)
```

### 5.10 Interactive plots with Bokeh

The arrays go straight into Bokeh, and Web-Mercator output sits on Bokeh's map tiles with no
conversion. `examples/bokeh/` has static plots, a standalone composite switcher and a live dashboard
(`bokeh serve --show bokeh_dashboard.py --args /path/to/archive`). See examples/bokeh/README.md.

```python
x0, y0, x1, y1 = scene.grid.extent
rgba = np.ascontiguousarray(scene["dust"].data[::-1]).view(np.uint32)[..., 0]  # Bokeh: uint32, south first
p.image_rgba(image=[rgba], x=x0, y=y0, dw=x1 - x0, dh=y1 - y0)
```

### 5.11 Projection helpers

```python
x, y = fcirgb.lonlat_to_scan(23.7, 40.6)                    # radians
lon, lat = fcirgb.scan_to_lonlat(x, y)
X, Y = fcirgb.lonlat_to_scan(lon_grid, lat_grid)            # arrays, NaN where invisible
metres = X * 35786400.0                                     # = PROJ/GDAL geos coordinates
```

---

## 6. Threads, GIL, memory

- **The GIL is released** while Rust works (reading, rendering, writing). Other Python threads keep running, and a GUI or async loop does not freeze.
- **Calls are serialised.** libhdf5 is not thread-safe, so two `render` calls from different Python threads run one after the other (each one still uses all cores). The test suite checks this with four concurrent threads.
- **`threads=N`** limits one call to N worker threads (a private thread pool, so different calls can use different values). Default: all cores.
- **No copies.** The image arrays returned to Python are the buffers Rust rendered into. Large ones (≥ 8 MiB) come from the same huge-page allocator as in the CLI.
- **Memory** is as in the CLI (README → Good to know), plus the products you keep. `render` returns all products of the slot at once; for long archives use `iter_render`, which holds one slot at a time.
- **Ctrl-C** is noticed when the current call returns, not in the middle of a render.
- **Progress output** (`verbose=True`) is written by Rust to the process's stderr. In Jupyter it appears in the terminal that runs the server, not in the cell.
- **Panics**: the module is built with `panic = "unwind"` (profile `release-python`), so a bug in Rust raises `pyo3_runtime.PanicException` instead of killing Python.
- **Free-threaded Python** (3.13t/3.14t): the module declares `gil_used = false`; shared state is behind locks. The abi3 wheel does not cover free-threaded builds; build from source there (`pip install .`).

---

## 7. Development workflow

```bash
source .venv/bin/activate
maturin develop                         # after every Rust change (about 30-60 s with fat LTO)
pytest -q tests/test_python.py          # Python module tests (17)
cargo build --release && pytest -q      # everything: 71 CLI + 17 Python tests
cargo test --release                    # 43 Rust unit tests
```

Faster rebuilds while iterating (no LTO): `maturin develop --profile dev`. That is slow at run time; use it only to check that things compile and behave.

**Adding a new CLI option to Python.** Parse it in `parse_render_args` (src/lib.rs) as usual, then add the keyword in `_common_args()` (or in `render_to_files`) in `python/fcirgb/__init__.py`, and add a row to the table in §4.1.

**Adding a new native function.** Write a `#[pyfunction]` in `src/python.rs` and register it in `_fcirgb()` at the bottom. Add its signature to `python/fcirgb/_fcirgb.pyi`, then a friendly wrapper in `__init__.py`. Long-running work goes inside `py.detach(|| ...)`, and anything touching HDF5 inside `locked(...)`.

**Version.** The Python package version comes from `Cargo.toml` (`dynamic = ["version"]`): bump it there only.

---

## 8. Building wheels and publishing to PyPI

Step-by-step maintainer checklist (upload to GitHub, trial run, PyPI setup, tagging a release): [RELEASING.md](RELEASING.md).

### 8.1 A wheel on your machine

```bash
maturin build                            # → target/wheels/fcirgb-0.7.0-cp39-abi3-linux_x86_64.whl
maturin build --features python,static  # HDF5 built in: the wheel works without libhdf5
maturin sdist                            # source package (pip builds it with Rust on install)
```

The wheel is **abi3**: one file works on every CPython ≥ 3.9 on that platform.

A wheel built against the system libhdf5 needs the same libhdf5 on the target machine. For wheels you give to other people, always use `--features python,static`.

> **Always name `python` when you pass `--features`.** Features given on the maturin command line *replace* the list in pyproject.toml. With `--features static` alone, PyO3 is not compiled in, and maturin quietly builds a useless "cffi" wheel.

### 8.2 Portable Linux wheels (manylinux)

`pip` only accepts a Linux wheel on other machines if it is built in an old-glibc "manylinux" container. maturin does this with Docker:

```bash
docker run --rm -v "$(pwd)":/io ghcr.io/pyo3/maturin build --features python,static --compatibility manylinux_2_28 -o dist
```

### 8.3 CI: `.github/workflows/python-wheels.yml`

It is a draft, not yet run, like `release.yml`. On a `v*` tag (or a manual run) it:

1. builds manylinux_2_28 wheels for x86_64 and aarch64, and a macOS arm64 wheel, all with static HDF5;
2. builds the sdist;
3. installs the x86_64 wheel on a clean runner, **without libhdf5**, and runs `tests/test_python.py`;
4. on a tag, uploads everything to PyPI.

### 8.4 Publishing to PyPI, once

1. Create an account on https://pypi.org and enable 2FA. Check that the name `fcirgb` is free.
2. On PyPI: *Your account → Publishing → Add a new pending publisher*. Enter owner `mixstam1821`, repository `fcirgb`, workflow `python-wheels.yml`, environment `pypi`.
3. On GitHub: *Settings → Environments → New environment* named `pypi` (optionally require your approval).
4. Bump `version` in `Cargo.toml`, commit, then `git tag v0.8.0 && git push --tags`.
5. Afterwards anyone can `pip install fcirgb`.

Test first with TestPyPI: register the same pending publisher on https://test.pypi.org, and add `repository-url: https://test.pypi.org/legacy/` to the publish step.

Manual alternative: `pip install twine && twine upload dist/*`.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'fcirgb._fcirgb'` | The native part is not built in this environment: `maturin develop` (or `pip install .`) with the right virtualenv active. Don't run Python from inside `python/` itself. |
| `maturin develop` says "Couldn't find a virtualenv" | Activate one first (`python3 -m venv .venv && source .venv/bin/activate`), or use `pip install .`. |
| Build: `HDF5 not found` / `hdf5.h: No such file` | `sudo apt install libhdf5-dev pkg-config`, set `HDF5_DIR`, or build with `--features python,static` (needs cmake). |
| Build: `edition2024 is required` / old rustc | `rustup update`. |
| `ImportError: libhdf5_serial.so.103: cannot open shared object file` | The wheel was built against a system libhdf5 that the machine running it doesn't have. Install libhdf5 there, or build the wheel with `--features python,static`. |
| maturin warns "missing cffi package dependency", wheel tagged `py3-none` | You passed `--features static` without `python`. Use `--features python,static`. |
| `fcirgb.FcirgbError: the inputs hold 2 slots` | Pick one with `slot=` (index or timestamp), or use `iter_render`. |
| `need the slot time` | The files were renamed, so the time can't be read from the EUMETSAT names; `sunz` / `night` need it. |
| `output would be ... px (> --max-pixels ...)` | Larger `res` or smaller `bbox`, or raise `max_pixels=`. |
| Python is killed instead of raising | You built with `maturin develop --release` (`panic = "abort"`). Rebuild with plain `maturin develop`. |
| Slow in Python but fast in the CLI | You built with `--profile dev`. Rebuild with plain `maturin develop`. |
| The `fcirgb` command is the old binary | `which -a fcirgb`: the pip one is in `.venv/bin`, cargo's in `~/.cargo/bin`. Both run the same code once rebuilt. |
| `warning: Failed to set rpath ... patchelf` | Harmless for `maturin develop`. `pip install patchelf` silences it. |

---

## 10. What changed in the Rust code

For the maintainer. Nothing user-visible changed in the CLI: the 71 existing end-to-end tests and the 43 unit tests pass unchanged. A byte-for-byte comparison of 15 output files (PNG, GeoTIFF, GIF, world files, overlays, labels, all three projections, `--threads`) made by the old and new binaries showed no differences.

1. **`src/main.rs` → `src/lib.rs`**, plus a new 3-line `src/main.rs`. The library exposes one public function, `cli_main(args) -> exit code`. Everything else stays private; the bindings in `src/python.rs` are a child module, so they can use private items through `use super::*`.
2. **`run_render` split into reusable parts** that the CLI and Python share:
   - `parse_render_args()` → `RenderArgs` (all options, checked);
   - `parse_jobs()`, `job_channels()`, `job_units()`;
   - `GridSpec` (`--proj/--res/--bbox/--max-pixels`: defaults, fixed grid, `load()` with the crop window, `slot_grid()` for geos, `name_bounds()`);
   - `OverlayOpts::build()` and `natural_earth()` (Natural Earth now cached for the whole process);
   - `execute_render()` (the file-writing loop, unchanged logic; now returns the paths written);
   - `render_in_memory()` (one slot → images, for Python).
3. **`--threads`** now runs the render in a private rayon pool (`with_threads`) instead of `build_global()`. The result is the same for the CLI, and a library can do it more than once per process.
4. **`note!` macro** replaces `eprintln!` for progress lines and notes, so Python can silence them (`set_quiet`). Errors still print in the CLI.
5. **Cargo.toml**: `[lib] crate-type = ["rlib", "cdylib"]`; optional `pyo3` (abi3-py39) and `numpy`; feature `python` (= pyo3 + numpy + `pyo3/extension-module`); profile `release-python` (release + `panic = "unwind"`).
6. The global huge-page allocator is unchanged and also active in the Python module. Arrays handed to NumPy are freed through it, which is correct: they were allocated by it.

![fcirgb logo](https://raw.githubusercontent.com/mixstam1821/fcirgb/main/Screenshot_20261208_235706.png)

**Turns MTG FCI Level-1c chunk files into georeferenced RGB composites and calibrated channels, fast with Rust.**

<p align="center">
  <img src="https://github.com/user-attachments/assets/72847011-0576-45b9-a1e4-88f71ceafe28" width="300" alt="gif1">
   <img src="https://github.com/user-attachments/assets/297200ce-7669-4d52-9314-d52342875115" width="300" alt="gif1">  
</p>
<p align="center">
   <img src="https://raw.githubusercontent.com/mixstam1821/fcirgb/main/assets/Screenshot_20261209_154341.png" width="600" alt="gif1">
</p>

One binary, written in Rust: no Python, no satpy, no server needed. The same engine is also a Python package (see [Python](#python)). Point it at a folder of FCI `.nc` files and choose a composite such as `dust` or `airmass`, or a single channel such as `ir_105`.

* **Fast:** a full-disk dust composite in about 0.3 s, and three composites in about 0.6 s. That is roughly 80–115× faster than satpy's nearest-neighbour resampler, with 4–7× less memory (see [Benchmarks](#benchmarks)).
* **Projections:** Web-Mercator (for web maps), lat/lon, or the satellite's own geostationary view with no resampling.
* **Formats:** PNG (optionally with a world file) or GeoTIFF that opens directly in QGIS and GDAL.
* **Daytime composites:** optional solar-zenith correction, and blending into a night composite across the day/night line.
* **Quick-looks:** coastlines, borders, a lat/lon grid and a time label drawn on the image; GIF or MP4 animations across slots.
* **Python:** `fcirgb.render()` gives NumPy arrays with their georeferencing, pixel-identical to the CLI's files; Bokeh examples included.
* **Input:** FDHSI (1 km / 2 km) and HRFI (500 m / 1 km) files.

**Platforms:** Linux (x86_64, aarch64) and macOS (Apple Silicon). Windows is not supported natively; use WSL.

```bash
fcirgb render dust ./slot -o out/
```

Originally, it was created to be used by [Xenia](https://github.com/mixstam1821/xenia) to build the png images in Mercator projection in order to be correctly placed on the 3D globe. Now, after all improvements and additions, it works on its own.

Download the html and see the full fcirgb python showcase: https://zenodo.org/records/25285206

---

## How it works

```
 .nc chunk files ──► 1. read + calibrate ──► 2. project + sample ──► 3. colour ──► PNG / GeoTIFF
```

1. **Read.** An FCI slot is ~40 chunk files, each holding a strip of the full disk. fcirgb fetches every compressed HDF5 block, then decompresses and calibrates the blocks in parallel on all CPU cores. Counts become brightness temperature (K) for IR/WV channels, and reflectance (%) for VIS/NIR channels. Blocks outside your `--bbox` are skipped.
2. **Project.** For every output pixel, it converts the map position (Web-Mercator or lat/lon) to lon/lat. The geostationary (CGMS) formula then gives the satellite scan angle, and it picks the matching source pixel in each channel, using nearest or bilinear sampling. With `--proj geos` there is nothing to reproject: output pixels are the source pixels.
3. **Colour.** It applies the composite recipe: each of R, G and B is a channel or a difference of two channels, stretched to `min…max` with a gamma. Off-disk and missing pixels are left transparent. For a single channel, the calibrated value itself is written, as float32.

The sun position for `--sunz` and `--night` is computed per pixel from the slot time.

This is inverse mapping: no KD-tree, no PROJ, and no intermediate reprojected arrays.

---

## Benchmarks

One real MTG FCI full-disk slot (FDHSI, 2026-12-07 11:50 UTC), Web-Mercator output of the full disk (`--bbox=-81,-81,81,81`) at 8.8 km pixels (about 2049 × 3685 px), on an Intel Core i7-1255U (12 threads, 31 GB RAM). Median of 3 runs after one warm-up run. Time is the whole process (start-up, reading, rendering and PNG writing); memory is the peak resident set size.

| Engine | 1 composite (dust) | 3 composites (dust, airmass, ash) | Peak memory (3 composites) | PNG size (3 composites) |
|---|---:|---:|---:|---:|
| satpy + pyresample, nearest | 25.3 s | 66.5 s | 3.2 GB | 31.9 MB |
| satpy + pyresample, kdtree ¹ | 11.9 s | 25.6 s | 3.4 GB | 20.6 MB |
| numba port (nearest) | 2.04 s | 3.34 s | 1.1 GB | 38.0 MB |
| C++ port, first version (nearest) | 1.71 s | 3.69 s | 1.5 GB | 47.3 MB |
| C++ port, optimized (nearest) | **0.28 s** | **0.50 s** | 0.8 GB | 59.4 MB ² |
| **fcirgb, Rust (nearest)** | 0.30 s | 0.57 s | 0.8 GB | 59.4 MB ² |
| C++ port, optimized (bilinear) | 0.31 s | 0.56 s | 0.8 GB | 62.1 MB ² |
| **fcirgb, Rust (bilinear)** | 0.36 s | 0.69 s | 0.8 GB | 62.1 MB ² |

¹ The kdtree path in `fci_export.py` first shrinks the source to 2048 × 2048 pixels, so it does less work than the other engines, which read the full 5568 × 5568 channels. The nearest-neighbour row is the like-for-like satpy comparison.
² fcirgb and the optimized C++ port default to `--compress fast`, which writes quickly but gives larger files; use `--compress best` for smaller files (the pixels are identical, PNG compression is lossless). The numba port and the first C++ port use heavier compression, which is part of why their PNGs are smaller and their write times longer. The satpy rows come from an earlier run on the same machine; the numba and first-C++ rows reproduced within 3 % between the two runs.

**Result.** For this slot, fcirgb is about 85× (one composite) to 115× (three composites) faster than satpy's nearest resampler, 40–45× faster than the satpy kdtree path, and 6–7× faster than the numba port and the first C++ port, with 4–7× less memory than satpy. Three composites cost only about 1.9× one composite, because the channels are read once and shared.

**Rust vs. an optimized C++ port.** The first C++ port was a straight translation of the algorithm and was about 6× slower than fcirgb. Once the C++ port used the same design as the Rust engine (raw compressed-chunk reads with `pread`, parallel inflate and calibration, uninitialised buffers, huge pages for the large arrays), the two are in the same performance class. The optimized C++ port is faster by 7–14 % with nearest sampling (0.28 vs 0.30 s, 0.50 vs 0.57 s) and by 14–19 % with bilinear sampling (0.31 vs 0.36 s, 0.56 vs 0.69 s). Memory and output size are identical. Reading is now equal (0.17 vs 0.18 s for one composite); the remaining difference is in the bilinear render stage (0.09 vs 0.12 s). The performance comes mostly from the design, not from the language: the same algorithm cost 6× more in its first C++ form.

**Why fcirgb is written in Rust.** Both versions are fast, and 0.02–0.1 s per slot is not a reason to choose a language. Rust was chosen because:

- `cargo build` gives one binary on Linux, macOS and Windows, with no CMake, no `find_package`, and no compiler or ABI differences to debug on users' machines. `--features static` builds HDF5 into it.
- The hot loops write pixels from many threads into one shared grid. Rust confines the `unsafe` to the few places where rows are handed to workers, and the rest of the indexing is bounds-checked and covered by the normal compiler checks. Prebuilt releases and cross-compiling are straightforward.
- Tests, benchmarks and dependencies (rayon, png, libdeflater, gif) live in one toolchain.

The optimized C++ port stays in `benchmarks/` as a reference and as a check that the Rust engine is not leaving large speed on the table. C++ would be the better choice for a tool that depends on a C++-only library such as GDAL or PROJ.

**Agreement with the ports.** The numba and C++ ports are pixel-identical to fcirgb (nearest): 0 differing pixels, 0 alpha mismatches. The speed differences therefore come from the implementation, not from a different result. The satpy nearest resampler gives slightly different pixels (2.4 % of the alpha values differ, mean RGB difference about 2.8 out of 255) because it uses its own grid and resampling conventions. This shows that the engines differ, not which one is closer to the truth; for that, check coastlines against a base map (see Real-data check).

**Limits of this benchmark.** One slot, one machine, IR/WV composites only, at a coarse 8.8 km pixel size, with a warm file cache. The optimized C++ port was written after, and from, the Rust code. Results will differ on other hardware and for visible composites or finer pixel sizes. Please open an issue if you see very different numbers.

**Reproduce it.** The script, the numba and C++ ports and the raw results are in `benchmarks/`:

```bash
SLOT="/path/to/unzipped/slot" bash benchmarks/benchmark.sh
```

---

## Install

You need **Rust 1.85+** ([rustup](https://rustup.rs)) and the **HDF5** development library.

```bash
# 1. Rust (distro cargo packages are usually too old)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh && source "$HOME/.cargo/env"

# 2. HDF5
sudo apt install -y build-essential pkg-config libhdf5-dev     # Ubuntu / Debian
# sudo dnf install gcc pkgconf hdf5-devel                      # Fedora
# brew install hdf5 pkg-config                                 # macOS

# 3. Build and install (to ~/.cargo/bin)
git clone https://github.com/mixstam1821/fcirgb.git && cd fcirgb
RUSTFLAGS="-C target-cpu=native" cargo install --path .
fcirgb --version
```

| Situation | Command |
|---|---|
| Only build, don't install | `cargo build --release` → `target/release/fcirgb` |
| No system HDF5 | `cargo install --path . --features static` (builds HDF5 from source; needs `cmake`, slow the first time) |
| HDF5 in a custom place (e.g. conda) | `HDF5_DIR=/path/to/prefix cargo install --path .` |

`-C target-cpu=native` makes the binary faster on your machine, but it may not run on older CPUs. Leave it out if you will copy the binary to other machines.


**Prebuilt binary (Linux x86_64)** - Download from Releases, then:
```bash
  tar xzf fcirgb-v0.7.0-x86_64-linux.tar.gz
  ./fcirgb-v0.7.0-x86_64-linux/fcirgb --version
```

---

## Get data

Download **MTG FCI L1C Normal Resolution (FDHSI), 0°** from the EUMETSAT Data Store, collection `EO:EUM:DAT:0662`. Use the web UI, `eumdac`, the small download-only script [`tools/fci_download.py`](tools/fci_download.py) (needs `eumdac` and `python-dotenv`, and `EUMETSAT_KEY` / `EUMETSAT_SECRET` in a `.env` file), or [`fci-export`](https://github.com/mixstam1821/fcirgb/blob/main/tools/fci_export.py). Each product is one 10-minute slot, delivered as a zip: unzip it into a folder and pass that folder to fcirgb.

```bash
python tools/fci_download.py --start 2026-12-07T06:00 --end 2026-12-07T12:00 --freq 1h
fcirgb render dust downloaded_fci/ -o out/
```

For 500 m data, also download **FCI L1C High Resolution (HRFI), 0°**, collection `EO:EUM:DAT:0665` (see [HRFI](#hrfi-500-m) below).

No data yet? Make a synthetic slot. It is a smooth test pattern, not real weather:

```bash
pip install -r requirements-dev.txt
python tests/synth_fci.py demo/slot --n 1200
fcirgb render dust demo/slot -o demo/out --bbox=-60,-60,60,60 --res 5
```

---

## Usage

### Render

```bash
# One composite, default area (-75,-65,75,65) at 4 km
fcirgb render dust ./slot -o out/

# Several composites at once: each channel is read only once
fcirgb render dust,airmass,ash ./slot -o out/

# A region at 2 km. Only the chunks covering it are read, so it is faster.
fcirgb render airmass ./slot -o out/ --bbox=10,30,45,50 --res 2

# Full disk, smoother sampling, smaller files
fcirgb render natural_color ./slot -o out/ --bbox=-81,-81,81,81 --res 8 --resample bilinear --compress best

# A folder with many slots: one PNG per slot and composite, in time order
fcirgb render dust ./archive/ -o out/ --res 4

# Re-run into the same folder
fcirgb render dust ./slot -o out/ --overwrite
```

### Projections

```bash
# Web-Mercator, EPSG:3857 (default): for web maps
fcirgb render dust ./slot -o out/

# Lat/lon, EPSG:4326: --res in km or in degrees
fcirgb render dust ./slot -o out/ --proj latlon --bbox=-30,20,45,60 --res 0.05deg

# The satellite's own view: full disk at native resolution, no resampling
fcirgb render dust ./slot -o out/ --proj geos
fcirgb render airmass ./slot -o out/ --proj geos --bbox=10,30,45,50   # only the part that covers this box
fcirgb render dust ./slot -o out/ --proj geos --res 6                 # every pixel 6 km at nadir
```

With `--proj geos`, `--res native` (the default) gives 1 km for VIS/NIR composites and 2 km for IR composites. A composite that mixes both is made on the 1 km grid. `--bbox` selects the rectangle of the satellite view that covers the box.

### GeoTIFF and single channels

```bash
# Composite as an RGBA GeoTIFF
fcirgb render dust ./slot -o out/ --format tif

# PNG plus world file (.pgw) and .png.aux.xml, so GIS tools place it with the right CRS
fcirgb render dust ./slot -o out/ --world-file

# Calibrated channels as float32 GeoTIFF: brightness temperature in K, reflectance in %
fcirgb render ir_105,wv_63 ./slot -o out/ --format tif --proj geos
fcirgb render vis_06 ./slot -o out/ --format tif --proj latlon --bbox=-10,30,40,60 --res 0.01deg --sunz
```

Channels: `vis_04 vis_05 vis_06 vis_08 vis_09 nir_13 nir_16 nir_22 ir_38 wv_63 wv_73 ir_87 ir_97 ir_105 ir_123 ir_133`. Missing pixels are NaN.

### Sun correction and day/night blend

```bash
# Brighten the low-sun regions: reflectance / cos(solar zenith angle)
fcirgb render natural_color ./slot -o out/ --sunz

# Natural colour by day, night microphysics by night, blended across the terminator
fcirgb render natural_color --night night_microphysics ./slot -o out/ --sunz

# A wider or narrower twilight band (solar zenith angles in degrees)
fcirgb render true_color --night fog ./slot -o out/ --twilight 80,90
```

`--night` applies to every daytime (☀) composite in the list; the output is named `natural_color+night_microphysics`. Day is used up to a solar zenith angle of 85°, night from 88° (`--twilight 85,88`). `--sunz` uses the full correction up to 88°, then fades it to zero at 95°, as satpy does. The sun is computed for the slot start + 5 minutes.

### Coastlines, borders, grid and label

```bash
fcirgb render dust ./slot -o out/ --coastlines --borders --grid --label
fcirgb render airmass ./slot -o out/ --proj geos --coastlines=black --grid=15 --line-width 1.5
fcirgb render natural_color ./slot -o out/ --coastlines --label="Storm Daniel  {time}"
fcirgb render dust ./slot -o out/ --lines my_regions.geojson --lines-color "#ff00ff"
```

* Coastlines and borders come from [Natural Earth](https://www.naturalearthdata.com) (public domain), built into the binary at 1:50m and 1:10m. 1:10m is used automatically for pixels finer than 3 km; force one with `--overlay-detail 50m|10m`.
* Colours: a name (`yellow white black red green blue cyan magenta orange grey`) or `#RRGGBB` / `#RRGGBBAA`. Defaults: coastlines yellow, borders white, grid light grey (`--grid-color`), your lines cyan.
* `--lines` reads any GeoJSON with lines or polygons (e.g. Natural Earth rivers, your regions); repeat it for several files.
* `--label` writes a text box in the bottom-left. Placeholders: `{composite}`, `{time}` (`2026-06-20\n12:00 UTC`), `{timestamp}`. The default is `MTG FCI  {composite}  {time}`.
* Overlays work in all projections and formats (PNG, RGBA GeoTIFF, animations). They are not drawn on single-channel data.

### Animation

```bash
# One GIF per composite, one frame per slot (all slots found in the folder, in time order)
fcirgb render dust ./archive/ -o out/ --gif --label --coastlines --res 8

# MP4 (needs ffmpeg), 6 frames per second, without keeping the single images
fcirgb render natural_color --night night_microphysics ./archive/ -o out/ --mp4 --fps 6 --no-frames
```

The file is named `{composite}_{first slot}_{last slot}.gif` (or `.mp4`). GIF frames are limited to 256 colours and on/off transparency; in MP4, transparent pixels become black. GIFs of large frames get big, so use `--res 8` or more for them.

### HRFI (500 m)

The HRFI product has four channels: `vis_06` and `nir_22` at 500 m, `ir_38` and `ir_105` at 1 km. Pass HRFI files alone or together with the FDHSI files of the same slot. A channel found in HRFI files is read from HRFI, and every other channel from FDHSI.

```bash
# 500 m reflectance as a float GeoTIFF, on the native grid
fcirgb render vis_06 ./hrfi_slot -o out/ --proj geos --bbox=20,35,30,42 --format tif

# Natural colour with VIS0.6 at 500 m (NIR1.6 and VIS0.8 from FDHSI)
fcirgb render natural_color ./fdhsi_slot ./hrfi_slot -o out/ --bbox=20,35,30,42 --res 0.5

# Use the FDHSI channels only
fcirgb render natural_color ./fdhsi_slot ./hrfi_slot -o out/ --no-hrfi
```

The log line says which channels came from HRFI. Only the part of each channel that the `--bbox` needs is held in memory, so regional 500 m renders stay small. A full-disk 500 m channel alone takes about 2 GB.

### Python

The same engine as a Python module (PyO3): composites and calibrated channels as NumPy arrays, with their georeferencing, or files exactly like the CLI.

```bash
pip install fcirgb            # from PyPI: prebuilt wheels for Linux and macOS, HDF5 included
pip install .                 # or from this repo; needs Rust + libhdf5-dev (see docs/PYTHON.md)
```

```python
import fcirgb

scene = fcirgb.render("dust,ir_105", "./slot", bbox=(10, 30, 45, 50), res=2, coastlines=True)
scene["dust"].data            # uint8 (H, W, 4) RGBA
scene["ir_105"].data          # float32 (H, W), brightness temperature in K, NaN = no data
scene.grid.crs, scene.grid.geotransform
lon, lat = scene.grid.lonlat()

fcirgb.render_to_files("airmass", "./archive", out_dir="out", animation="gif", res=8)
```

The GIL is released while Rust works, the arrays are not copied, and the results are pixel-identical to the CLI's files. Full guide (install, API, examples, wheels, PyPI): [docs/PYTHON.md](docs/PYTHON.md). Interactive Bokeh plots and a live dashboard that switches composites: [examples/bokeh](examples/bokeh/README.md).

### Other commands

```bash
fcirgb recipes                          # list all composites
fcirgb info  ./slot/<one BODY file>.nc  # channels, shapes, projection, storage, read path
fcirgb project --lon 23.7 --lat 40.6    # lon/lat   -> scan angle  (JSON)
fcirgb project --x 0.05 --y 0.1         # scan angle -> lon/lat     (JSON)
fcirgb --version
fcirgb --help
```

### Render options

| Option | Default | What it does |
|---|---|---|
| `-o, --out-dir DIR` | `fcirgb_out` | Output folder (created if missing). |
| `--proj merc\|latlon\|geos` | `merc` | Output projection: Web-Mercator (EPSG:3857), lat/lon (EPSG:4326), or the geostationary satellite view. |
| `--bbox=W,S,E,N` | `-75,-65,75,65` (geos: full disk) | Area in degrees. Web-Mercator latitudes must be within ±85.05. |
| `--res R` | `4` (geos: `native`) | Pixel size: km (`4`, `2.5km`), degrees (`0.05deg`), or `native` (geos only). Km are true at the equator (merc, latlon) or at nadir (geos). |
| `--format png\|tif` | `png` | PNG, or GeoTIFF (deflate-compressed, CRS inside). |
| `--world-file` | off | With PNG: also write `.pgw` and `.png.aux.xml` with the CRS. |
| `--sunz` | off | Solar-zenith correction of VIS/NIR reflectance. |
| `--night NAME` | off | Blend daytime composites into composite `NAME` on the night side. |
| `--twilight LO,HI` | `85,88` | Day/night transition as solar zenith angles in degrees. |
| `--coastlines[=COLOR]` / `--borders[=COLOR]` | off | Draw Natural Earth coastlines / country borders. |
| `--grid[=STEP]`, `--grid-color C` | off (10°) | Lat/lon grid every STEP degrees. |
| `--lines FILE`, `--lines-color C` | – | Draw lines/polygons from a GeoJSON file (repeatable). |
| `--line-width PX` | `1` | Line width in pixels. |
| `--overlay-detail 50m\|10m` | auto | Natural Earth scale (auto: 10m below 3 km pixels). |
| `--label[=TEXT]` | off | Text box bottom-left; `{composite}` `{time}` `{timestamp}`. |
| `--label-color[=TEXT]` | black | Text color ; `example: red or "#ff00ff"`. |
| `--gif` / `--mp4` | off | One animation per composite across all slots (`--mp4` needs ffmpeg). |
| `--fps N` | `4` | Animation speed. |
| `--no-frames` | off | With `--gif`/`--mp4`: don't write the single images. |
| `--no-hrfi` | off | Ignore HRFI files. |
| `--resample nearest\|bilinear` | `nearest` | Sampling of the source grid. Bilinear skips missing neighbours. |
| `--compress fast\|default\|best` | `fast` | PNG / GeoTIFF compression. Always lossless; only file size and write time change. `fast` is the quickest but gives the largest files; `best` gives the smallest. |
| `--name-template T` | `{seq}_{composite}_{timestamp}_{west}_{south}_{east}_{north}.png` | Output file name; see below. |
| `--seq-start N` | `1` | First `{seq}` number. |
| `--seq-width N` | `3` | Zero padding of `{seq}` (`3` → `001`). |
| `--threads N` | all cores | Worker threads for reading and rendering. |
| `--max-pixels N` | `150000000` | Refuse outputs larger than this. |
| `--no-crop` | off | Read the whole disk even if `--bbox` is smaller. Same image, slower; useful only for debugging. |
| `--no-flip-x` | off | Don't mirror the file's x axis. Real FCI files need the default. |
| `--overwrite` | off | Without it, an existing output file stops the run before anything is read. |

**Inputs** can be `.nc` files and/or folders. Folders are searched recursively for `.nc` files. Files are grouped into slots by date and repeat-cycle number from the EUMETSAT file name. TRAIL files are ignored automatically.

**Name placeholders:** `{seq}` `{composite}` `{timestamp}` (e.g. `20260612T140000`) `{west}` `{south}` `{east}` `{north}`. `{seq}` counts across slots and composites in time order. For example, 2 slots × `dust,airmass` give `001` to `004`. With `--proj geos`, `{west}`…`{north}` are the requested `--bbox` (or ±81.3° for the full disk). The extension follows `--format`.

```bash
fcirgb render dust ./archive -o frames/ --name-template "{composite}_{seq}.png" --seq-width 4
# -> dust_0001.png, dust_0002.png, ...   (ready for an animation)
```

---

## Output

| | PNG | GeoTIFF (`--format tif`) |
|---|---|---|
| Composites | RGBA, 8 bit | RGBA, 8 bit |
| Single channels | – | 1 band, float32, NaN = no data |
| CRS stored | `fcirgb:*` text keys; GDAL reads it with `--world-file` | GeoTIFF keys (EPSG:3857, EPSG:4326, or geostationary) |

Row 0 is north. Off-disk and missing pixels are transparent (or NaN). The pixel grid snaps to whole pixels, so the real bounds can differ slightly from `--bbox`. The exact values are stored in every file:

| Key (PNG text / GeoTIFF metadata) | Example |
|---|---|
| `fcirgb:bounds` / `fcirgb_bounds` | `-75.000000,-64.997179,74.982720,65.000000`: outer edges in lon/lat (W,S,E,N); not written for geos |
| `fcirgb:extent` / `fcirgb_extent` | outer edges in CRS units (xmin,ymin,xmax,ymax): metres for merc and geos, degrees for latlon |
| `fcirgb:crs` / `fcirgb_crs` | `EPSG:3857`, `EPSG:4326`, or `+proj=geos +h=35786400 ... +sweep=y` |
| `fcirgb:composite` / `fcirgb_composite` | `dust`, `natural_color+night_microphysics`, `ir_105` |
| `fcirgb:slot` / `fcirgb_slot` | `20260612T140000` |
| `fcirgb:units` / `fcirgb_units` | single channels only: `brightness temperature K` or `reflectance %` |
| `fcirgb:version` / `fcirgb_version` | `0.7.0` |

GeoTIFF keys use `_` because GDAL treats `:` as a separator. Read them in Python with:

```python
from PIL import Image;  Image.open("x.png").text["fcirgb:bounds"]
import rasterio;        rasterio.open("x.tif").tags()["fcirgb_crs"]
```

Geostationary coordinates are in metres: scan angle (radians) × satellite height above the ellipsoid. PROJ, GDAL, QGIS, cartopy and satpy all use this convention.

---

## Composites

| Name | R | G | B |
|---|---|---|---|
| `dust` | IR12.3−IR10.5 [−7.1, 2.4] | IR10.5−IR8.7 [0.2, 12.7] γ2.5 | IR10.5 [260.9, 289] |
| `ash` | IR12.3−IR10.5 [−7.1, 2.4] | IR10.5−IR8.7 [−3.2, 4.4] | IR10.5 [242.8, 303.1] |
| `fog` | IR12.3−IR10.5 [−4, 2] | IR10.5−IR8.7 [0, 6] | IR10.5 [243, 283] |
| `night_microphysics` | IR12.3−IR10.5 [−4, 2] | IR10.5−IR8.7 [−4, 6] | IR10.5 [243, 293] |
| `24h_microphysics` | IR12.3−IR10.5 [−7.1, 2.4] | IR10.5−IR8.7 [0.2, 5.2] γ1.2 | IR10.5 [247.8, 303.1] |
| `airmass` | WV6.3−WV7.3 [−23.8, 1.4] | IR9.7−IR10.5 [−39.7, 4.1] | WV6.3 [244.5, 209.4] |
| `overshooting_tops` | WV6.3−IR10.5 [−23.8, 6.4] | IR9.7−IR10.5 [−29.9, 23.6] | WV6.3 [244.5, 191.4] |
| `natural_color` ☀ | NIR1.6 [0, 100] | VIS0.8 [0, 100] | VIS0.6 [0, 100] |
| `cloud_phase` ☀ | NIR1.6 [0, 50] | NIR2.2 [0, 50] | VIS0.6 [0, 100] |
| `day_microphysics` ☀ | VIS0.8 [0, 100] | NIR1.6 [0, 60] γ2.5 | IR10.5 [203, 323] |
| `cloud_type` ☀ | NIR1.3 [0, 10] γ1.5 | VIS0.6 [0, 80] γ0.75 | NIR1.6 [0, 80] |
| `fire_temperature` ☀ | IR3.8 [273, 333] γ0.4 | NIR2.2 [0, 100] | NIR1.6 [0, 75] |
| `snow` ☀ | VIS0.8 [0, 100] γ1.7 | NIR1.6 [0, 70] γ1.7 | (IR3.8 − 270 K)·0.5, clipped 0–30 [0, 30] γ1.7 |
| `true_color` ☀ | sigmoid(VIS0.6^(1/2.3)) | sigmoid((0.85·VIS0.5 + 0.15·VIS0.8)^(1/2.3)) | sigmoid(VIS0.4^(1/2.3)) |

IR/WV values are in K; VIS/NIR values are reflectance in %. Stretch: `out = clamp((v − min)/(max − min), 0, 1)^(1/γ)`. When `min > max` the channel is inverted. Names are case-insensitive, and `-` equals `_` (`natural-color` works).

☀ = uses solar channels without solar-zenith correction, so the night side is dark.

---

## Good to know

* **Memory:** only the part of each channel that `--bbox` needs is kept. For the full disk, each 2 km channel (IR/WV) takes ~125 MB, each 1 km channel ~500 MB and each 500 m HRFI channel ~2 GB; `dust` needs ~0.4 GB and `natural_color` ~1.5 GB. A regional render needs much less (a 25° x 25° box: under 0.2 GB). A float GeoTIFF needs another 4 bytes per output pixel.
* **File size:** GeoTIFFs larger than 2 GB are refused (no BigTIFF); use a larger `--res` or a smaller `--bbox`. PNGs are larger with the default `--compress fast`; use `--compress best` to shrink them (slower to write, same pixels).
* **Speed:** reading is fast (a full-disk IR composite is read in about 0.2–0.3 s); most of the time goes into rendering the output pixels and writing the PNG, so a larger `--res` or a smaller `--bbox` is faster because there are fewer pixels to compute (and fewer chunks to read). Rendering several composites in one call shares the read.
* **Check a new data source:** run `fcirgb info <file>`. Every channel should say `path=direct`. `fallback` still works but is slower; please open an issue with the `info` output.
* **Real-data check:** drag a GeoTIFF (or a PNG made with `--world-file`) into QGIS over a base map. Coastlines should line up, in every projection. See [docs/DATA.md](docs/DATA.md).

| Problem | Fix |
|---|---|
| `channel … not found in any of the N input files` | Wrong product (HRFI/L2), or only TRAIL files in the folder. |
| `output would be … px (> --max-pixels …)` | Use a larger `--res` or a smaller `--bbox`. |
| Transparent stripes | Missing chunk files (partial download). |
| `natural_color` mostly black | Night side of the disk: add `--night night_microphysics`. |
| `--sunz / --night need the slot time` | The files were renamed; the time is read from the EUMETSAT file name. |
| `single channels are written as … GeoTIFF` | Add `--format tif`. |
| `--mp4 needs ffmpeg on the PATH` | Install ffmpeg (`apt install ffmpeg`, `brew install ffmpeg`) or use `--gif`. |
| `frame size changed` (animation) | Slots of different products/areas in one folder; render them separately. |
| Build: HDF5 not found | Install `libhdf5-dev pkg-config`, set `HDF5_DIR`, or use `--features static`. |
| Build: `edition2024 is required` | Rust too old; install it with rustup. |

---

## Testing

```bash
cargo test --release                          # 43 unit tests (projection, recipes, sampling, calibration, sun, GeoTIFF, overlays, ...)
pip install -r requirements-dev.txt
cargo build --release && pytest -q            # 71 end-to-end tests against numpy + pyproj, GDAL (rasterio), pvlib and ffprobe
maturin develop && pytest -q tests/test_python.py   # 17 tests of the Python module (skipped when it is not installed)
```

## License

MIT. Copyright (c) 2026 Dr. Michael Stamatis.

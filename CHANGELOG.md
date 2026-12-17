# Changelog

## Unreleased
* Fork additions for reproducing satpy's FCI layers (docs/BETTER_FORECAST_FORK.md): `--sun-offset`, `--sun-ref nominal|start`, `--sunz-reduce`, `--rayleigh` with `--sat-pos` (satpy's `rayleigh_corrected` from the pyspectral table), recipes `hrv_clouds`, `day_night`, `ir_sandwich`; the sun position now follows pyorbital (the NOAA series was up to 0.5 degree off); `tools/make_ir_palette.py`, `tools/make_rayleigh_table.py` regenerate the two embedded tables. `--shift DROW,DCOL` (rigid cubic-spline shift of every channel: the jitter correction) and `--geos-extent` (an exact geostationary window as the output grid).
* Python module (PyO3, built with maturin): `fcirgb.render()` returns composites and calibrated channels as NumPy arrays with their georeferencing (`Scene`, `Product`, `GridInfo` with `lonlat()` / `rowcol()` / `to_xarray()`); `render_to_files()` writes files exactly like the CLI; `iter_render()`, `find_slots()`, `recipes()`, `info()`, vectorised `lonlat_to_scan()` / `scan_to_lonlat()`; `pip install` also installs the `fcirgb` command. GIL released, no array copies, abi3 wheels (CPython >= 3.9). See docs/PYTHON.md.
* Code split into a library (`src/lib.rs`) and a thin binary (`src/main.rs`); `run_render` split into reusable parts shared with Python. CLI output byte-identical.
* `--threads` uses a private thread pool instead of the global one.

## 0.7.0
* Overlays: `--coastlines`, `--borders` (Natural Earth 1:50m and 1:10m, public domain, built in; detail follows the pixel size), `--grid[=STEP]`, `--lines FILE.geojson`, `--label[=TEXT]`, colours and `--line-width`. Anti-aliased, in every projection and format.
* Animations: `--gif` / `--mp4` (ffmpeg) with one frame per slot, `--fps`, `--no-frames`. GIF frames are encoded in the background while the next slot is read.
* HRFI input: `data/<ch>_hr` groups (vis_06 and nir_22 at 500 m, ir_38 and ir_105 at 1 km) are read and replace the FDHSI channel of the same slot; `--no-hrfi` turns this off. `info` lists HRFI groups.
* Channel grids are cropped to the area `--bbox` needs: regional renders use 5-10x less memory, and chunks are read only for the cropped part.
* Render loop restructured (per-row geometry, solar-zenith code compiled out when unused): default output speed and pixels unchanged.

## 0.6.0
* `--proj merc|latlon|geos`: Web-Mercator (default, unchanged), lat/lon EPSG:4326, or the native geostationary view (no resampling; `--res native` = source pixels, `--bbox` = covering window).
* `--format tif`: GeoTIFF output (deflate, written in parallel) with the CRS inside; geostationary GeoTIFFs are read by GDAL/QGIS as `+proj=geos`.
* Single channels (`render ir_105 --format tif`): calibrated float32 (K or %), NaN as no data.
* `--world-file`: `.pgw` + `.png.aux.xml` next to PNGs, so GIS tools know the CRS.
* `--sunz`: solar-zenith correction of VIS/NIR reflectance; `--night NAME` and `--twilight LO,HI`: day/night blending of daytime composites.
* `--res` accepts km (`4`, `2.5km`), degrees (`0.05deg`) and `native`.
* New metadata key `fcirgb:extent` (outer edges in CRS units) and `fcirgb:units`; `fcirgb:bounds` is not written for geos outputs. Unknown `--options` are now an error.
* Merc output is pixel-identical to 0.5.0.

## 0.5.0
* Rewritten reader: raw HDF5 chunks (`H5Dread_chunk`) are inflated (libdeflate), unshuffled and calibrated in parallel outside libhdf5, directly into the channel grids. Several times faster reading on multi-core machines.
* Calibration through per-channel lookup tables (no per-pixel `log`/`pow`); results are bit-identical to the direct formulas.
* Chunk culling: chunks outside the `--bbox` footprint are not read. `--no-crop` reads everything.
* New `--threads N`; `fcirgb info` shows dtype, chunking, filters and read path per channel; read timing breakdown in the log.
* Supports HDF5 1.10.3 to 2.x (system or `--features static`); other filter pipelines fall back to a slower but correct path.
* `day_microphysics`: VIS0.8 stretch back to [0, 100] as documented.
* Single source file `src/main.rs`; the `--no-default-features` pure-math library build was removed (no library crate any more).

## 0.4.0
* `render dust,airmass,ash`: several composites in one call; the union of their channels is read once per slot.
* `--seq-start`, `--seq-width` for `{seq}` numbering.

## 0.3.0
* New composites `snow` and `true_color` (ports of the Xenia formulas; custom per-pixel functions in recipes).

## 0.2.2
* New `--compress fast|default|best` (lossless PNG compression; default `fast`).

## 0.2.1
* Fix: output was mirrored east-west on real FCI files. The file's x axis is now flipped by default; `--no-flip-x` restores the old behaviour.

## 0.2.0
* Recipes aligned with Xenia's `COMPOSITE_RECIPES`; added `24h_microphysics`, `overshooting_tops`, `cloud_phase`, `day_microphysics`, `cloud_type`, `fire_temperature`.
* PNG `tEXt` metadata: `fcirgb:bounds`, `fcirgb:crs`, `fcirgb:composite`, `fcirgb:slot`, `fcirgb:version`.
* The Python front-end now lives in its own repository: `fci-export`.

## 0.1.0
* Prototype.

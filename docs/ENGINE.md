# fcirgb engine internals

The `fcirgb` binary (Rust) converts MTG FCI L1C chunk files into Web-Mercator RGB PNGs. The `fci-export` front-end calls it, but it also works standalone.

```text
fcirgb render <COMPOSITE> <INPUTS>... [-o DIR] [--bbox=W,S,E,N] [--res KM]
              [--resample nearest|bilinear] [--name-template T] [--max-pixels N] [--overwrite]
fcirgb recipes                      # composites
fcirgb info <FILE.nc>               # channels, shapes, projection of one chunk file
fcirgb project --lon L --lat B      # geographic -> scan angle (JSON)
fcirgb project --x X --y Y          # scan angle -> geographic (JSON)
```

`--name-template` placeholders: `{seq} {composite} {timestamp} {west} {south} {east} {north}`
(default `{seq}_{composite}_{timestamp}_{west}_{south}_{east}_{north}.png`; `fci-export` passes a literal name instead).

Inputs are `.nc` files and/or directories (recursive). Files are grouped into slots by date + repeat-cycle number from the EUMETSAT file name; each slot becomes one PNG. TRAIL chunks are ignored; missing chunks leave transparent gaps.

## Pipeline

1. **Read** (`load_slot` in `src/main.rs`), in two phases:
   * *Metadata (serial):* every chunk file is opened once; for each needed channel the attributes, x/y, `start_position_row`, calibration coefficients, dtype, chunk shape and filter pipeline are read. Calibration is turned into a lookup table per (dtype, coefficients): IR/WV → brightness temperature (wavenumber, a, b, c1, c2), VIS/NIR → reflectance %, with `scale_factor`, `add_offset`, `_FillValue` and `valid_range` folded in. Tables are shared across chunk files when the coefficients match.
   * *Data (parallel):* one task per HDF5 chunk. Under a single mutex (libhdf5 is not concurrent) the chunk is fetched raw with `H5Dread_chunk` (`H5Dread_chunk2` on HDF5 2.x); outside the lock it is inflated (libdeflate), unshuffled, and calibrated through the table directly into the channel grid. Supported filters: deflate, shuffle, fletcher32. Anything else (or a contiguous dataset) falls back to a chunk-aligned `H5Dread` in the stored type; `fcirgb info` shows which path each channel takes.
   * *HRFI:* for each channel the reader also looks for `data/<ch>_hr`; if any file of the slot has it, that channel is read from HRFI files only (never mixed with FDHSI chunks).
   * *Culling:* the scan-angle extent of the output grid is estimated on a lattice (padded by the largest jump between lattice samples plus 3 source pixels); each channel grid is allocated only for the rows/columns inside that window (plus margin), and only chunks overlapping it are read. `--no-crop` disables this.

   Chunks are stitched with *relative* `start_position_row`, and the y spacing is taken from the data, so 0/1-based row numbering and north-up/south-up storage both work.
2. **Project** (`Geos` in `src/main.rs`): CGMS geostationary projection (sweep = y); ellipsoid and satellite parameters come from `/data/mtg_geos_projection`. Scan angles x/y are positive east/north and agree with `+proj=geos +sweep=y` (tests compare against pyproj).
3. **Render** (`render` in `src/main.rs`): `rayon` over output rows, one pass per output.
   * *Output grid* (`OutGrid`): Web-Mercator (metres), lat/lon (degrees) or geostationary (scan-angle radians). For Merc / LatLon, the trig is precomputed per row and per column, so the inner loop is a few multiplications, one `atan2`, one `asin` and the lookups. For Geos the output pixel *is* a scan angle: with `--res native` the grid is aligned to the finest loaded channel, so nearest sampling returns the source pixels unchanged. A `--bbox` becomes the scan-angle rectangle that covers it (lattice estimate plus margin), keeping every source pixel that overlaps it.
   * *Sampling*: each channel is sampled on its own grid (1 km and 2 km mix without resampling), nearest or NaN-aware bilinear.
   * *Sun* (`Sun`): NOAA general solar position formulas (declination and equation of time) for the slot start + 5 min; per pixel only `cos(SZA) = sin(lat) sin(decl) + cos(lat) cos(decl) cos(hour angle)`, with cos(hour angle) precomputed per column. `--sunz` multiplies VIS/NIR samples by `1/cos(SZA)` up to 88°, fading to 0 at 95° (satpy `sunz_corrected`). `--night` mixes the day and night RGB with a weight that is linear in cos(SZA) between the `--twilight` angles (satpy `DayNightCompositor`).
   * *Kernels*: RGB recipe, day/night blend of two recipes, or one channel as float32.
4. **Overlays** (`Overlay`): Natural Earth lines are stored as zlib-compressed, delta/varint-encoded polylines (`data/*.bin`, see `tools/make_overlay_data.py`) and embedded with `include_bytes!`. Each lon/lat vertex is projected to output pixel coordinates (Merc / LatLon formulas, or the forward geostationary projection; invisible points and jumps across ±180° break the line). Segments are rasterised into a coverage mask by distance to the segment (anti-aliased, max-combined so joints don't darken), then alpha-composited per layer: grid, borders, coastlines, custom lines. The label uses the public-domain 8x8 `font8x8` glyphs, scaled with the image.
5. **Animation** (`Anim`): frames are streamed per composite as slots finish: GIF through the `gif` crate (NeuQuant palette per frame, encoded on a background thread), MP4 by piping raw RGBA into `ffmpeg` (libx264, yuv420p).
6. **Write**:
   * `write_png`: PNG + `tEXt` metadata (`fcirgb:bounds` for merc/latlon, `fcirgb:extent`, `fcirgb:crs`, `fcirgb:composite`, `fcirgb:slot`, `fcirgb:version`, `fcirgb:units`). `--world-file` adds `.pgw` and a GDAL `.png.aux.xml` (SRS + geotransform).
   * `write_geotiff`: a small little-endian TIFF writer. Strips of ~256 KB are deflate-compressed in parallel (libdeflate; horizontal predictor for RGBA). GeoKeys: EPSG 3857 or 4326; the geostationary view is written the way GDAL writes it (user-defined model, ESRI PE string with `Geostationary_Satellite`, `Option` 0 = sweep y), so GDAL reads it back as `+proj=geos`. Metadata goes in `GDAL_METADATA` with `_` instead of `:` in the keys; float bands carry `GDAL_NODATA = nan`. Files over 2 GB are refused (no BigTIFF).

## File layout the reader expects

```text
/data/<ch>/measured/effective_radiance   (y, x) packed ints
/data/<ch>/measured/x, y                 scan angles (rad)
/data/<ch>/measured/start_position_row   scalar
/data/<ch>/measured/radiance_to_bt_conversion_{coefficient_wavenumber,coefficient_a,coefficient_b,constant_c1,constant_c2}
/data/<ch>/measured/channel_effective_solar_irradiance
/data/mtg_geos_projection                perspective_point_height, semi_major_axis, ...
/state/celestial/earth_sun_distance
```
`<ch>` ∈ `vis_04 vis_05 vis_06 vis_08 vis_09 nir_13 nir_16 nir_22 ir_38 wv_63 wv_73 ir_87 ir_97 ir_105 ir_123 ir_133`.

## Build variants

```bash
cargo build --release                        # system HDF5
cargo build --release --features static      # HDF5 built from source (needs cmake)
RUSTFLAGS="-C target-cpu=native" cargo build --release   # tuned for this CPU
```

## Adding a composite

Add a `Recipe` to `RECIPES` in `src/main.rs` (each of R, G, B is a channel or a difference of two channels plus `min, max, gamma`), add the same recipe to `COMPOSITE_RECIPES`/`bands_to_rgb_inputs` in the `fci-export` repo if you want its Python engine to match, and run `cargo test --release`.

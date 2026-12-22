# Additions for reproducing satpy's FCI layers (fork notes)

This branch adds what is needed to make, with fcirgb alone, the satellite layers of the better_forecast app that are made by satpy
today (`ingest/satellite.py`), checked pixel by pixel against satpy's output. Everything is off by default: without the new options and
recipes fcirgb behaves as upstream (the one exception is the sun position algorithm, below).

## New options (CLI, and keyword arguments of `fcirgb.render`)

| CLI | Python | What |
|---|---|---|
| `--sun-offset SECONDS` | `sun_offset=` | Time of the sun position, seconds after the reference time (default 300: unchanged). satpy uses 0. |
| `--sun-ref nominal\|start` | `sun_ref=` | Reference time: `start` = earliest sensing start of the files there are (default: unchanged; for a partial slot, e.g. only chunks 31-39, this is ~7 min after the cycle began); `nominal` = start of the 10-minute repeat cycle from its number in the file names (cycle n of the day starts at (n-1) x 10 min), which is the `start_time` satpy uses. |
| `--sunz-reduce` | `sunz_reduce=True` | `--sunz` plus satpy's `sunz_reduced` modifier (limit 80, max 90 degrees, strength 1.3), applied last. |
| `--rayleigh` | `rayleigh=True` | With `--sunz`: satpy's `rayleigh_corrected` on vis_04, vis_05, vis_06 (pyspectral table, `us-standard` atmosphere, aerosol `rayleigh_only`), between the sun correction and the reduction. |
| `--sat-pos LON,LAT,ALT_M` | `sat_pos=` | Position of the satellite for the Rayleigh correction (default 0,0,35786400). Use the actual one: satpy takes the mean of `state/platform/subsatellite_longitude`, `subsatellite_latitude` and `platform_altitude` of the files. With the nominal position the correction is 1.5-7 % off. |
| `--shift DROW,DCOL` | `shift=(drow, dcol)` | Move every channel back by DROW metres (rows down) and DCOL metres (columns east): the image's offset from where it usually is (the "jitter" of FCI L1c, 0.1-0.7 km from one cycle to the next). Each channel is moved at its own pixel size with a cubic B-spline, the maths of `scipy.ndimage.shift(order=3, mode="nearest")` (edge padding of 12 pixels, mirrored prefilter); empty pixels are filled from their row for the filter and put back where the linearly shifted mask exceeds 1 %, as satpy's pipeline in better_forecast did. Sun and satellite angles stay those of the output pixels. Measured against scipy on real channels: rms 1e-5 (vis_06, %) and 2e-4 K (ir_105); +0.25 s for a 500 m channel of the app's window. |
| `--geos-extent XMIN,YMIN,XMAX,YMAX` | `extent=(...)` | With `--proj geos --res KM`: the output grid is exactly this rectangle (geostationary metres) instead of following the source pixels, so a fixed window comes out pixel for pixel without cropping, and no pixel outside it is rendered (24 pixels of margin are still read for the spline). Not with `--bbox`. |

satpy's visible composites use `sunz_corrected` (`--sunz`), then `rayleigh_corrected` (`--rayleigh`), then `sunz_reduced`
(`--sunz-reduce`); `vis_08` gets no Rayleigh correction.

## New composites

| Name | What |
|---|---|
| `hrv_clouds` | satpy's: R = G = vis_06 (0..100), B = ir_105 inverted (323..203 K). Use `--sunz --sun-ref nominal --sun-offset 0`. |
| `day_night` | The better_forecast app's own day/night picture (not a satpy composite): sun-corrected VIS0.6 with cold cloud in the blue band by day, IR10.5 navy-to-white with low cloud (10.5 - 3.8 um) by night, blended by the solar zenith angle between 95 and 80 degrees. Needs vis_06, ir_105, ir_38 and the sun. |
| `ir_sandwich` | satpy's `ir_sandwich_with_night_colorized_ir_clouds`: colorized IR10.5 (satpy's spectral/greys palette) times the sun-corrected VIS0.6 by day, the colorized IR alone by night, blended between 88 and 78 degrees. |
| `geo_color` | GeoColor as the app draws it. Day: satpy's `true_color` (red vis_06; green from vis_05 and vis_08 weighted by NDVI; blue vis_04; the 1 km bands sharpened by vis_06 over its 2 x 2 mean; `cira_stretch`). Night: high clouds (IR10.5, latitude-dependent threshold) over low clouds (10.5 - 3.8 um, light blue) over black, no Black Marble. Blended between 88 and 78 degrees. **Python only** (needs a land mask). |

`day_night` and `ir_sandwich` are computed per pixel from the channels and the exact sun, and refuse `--sunz` (they apply their own correction).

`geo_color` is per pixel too, but takes the corrected reflectances: it needs the output on the satellite's grid (`proj="geos"`,
nearest), the corrections and a boolean land mask of the output's shape (True = land, for the low-cloud threshold):

```python
scene = fcirgb.render("geo_color", files, proj="geos", extent=extent, res=0.5, sunz_reduce=True, rayleigh=True, sat_pos=pos,
                      sun_ref="nominal", sun_offset=0, land_mask=land)
rgb = scene["geo_color"].data[..., :3]
```

## Sun position

`Sun` now uses pyorbital's algorithm (GMST from the AIAA formula, ecliptic longitude, right ascension and declination); the NOAA series used
before differed by up to 0.5 degree in zenith angle from it (and from satpy), which `1 / cos(zenith)` turns into ~10 % of a reflectance near
the terminator. `Sun::azimuth` and the satellite look angles (`sat_look`, pyorbital's `get_observer_look` in ECEF) are new.

## Embedded tables

`src/ir_palette.bin` (satpy's `colorized_ir_clouds`, 3201 RGB triples) and `src/rayleigh_fci.bin` (pyspectral's Rayleigh table at the
effective wavelengths of FCI vis_04/05/06: 444.3, 507.1, 635.6 nm). Regenerate with `tools/make_ir_palette.py` and
`tools/make_rayleigh_table.py` (need satpy and pyspectral; both reproduce the committed files byte for byte).

## How it was checked

One real FCI cycle at a time, against satpy's output on the same window (500 m, geostationary, chunks 31-39 of HRFI and FDHSI), for a day, a night,
a sunrise and a sunset cycle (2026-12-15/16). In levels of 255, day cycle: `ir_105`, `wv_63` identical; `day_night` p99 3; `ir_sandwich` 95 % identical,
p99 8; `cloud_type` mean 0.2; `hrv_clouds` R and G identical; GeoColor's `true_color` R identical, G and B mean 0.01-0.02 in the south half of the window. The Rayleigh amount agrees with
satpy's to 0.0001 % reflectance. Known differences: satpy applies the angles at the source pixel of 1 km channels (fcirgb at each output pixel;
matters beyond ~80 degrees); satpy's nearest-neighbour resample of 1 km pixels to a 500 m grid is not a clean 2 x 2 copy at high latitudes
(fcirgb's is); fcirgb has data in a strip along the north-east limb where satpy has none.

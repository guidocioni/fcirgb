# Real-data guide

Product: MTG FCI Level 1c Normal Resolution (FDHSI), EUMETSAT Data Store collection `EO:EUM:DAT:0662`. Download with the Data Store web UI, `eumdac`, or the `fci-export` front-end, then unzip each product into a folder.

## Smoke test without data

```bash
pip install -r requirements-dev.txt
python tests/synth_fci.py demo/slot.zip_extracted --n 1200
fcirgb render dust demo/slot.zip_extracted -o demo/out --bbox=-60,-60,60,60 --res 5
```
The image is a smooth gradient by design.

## First real-data check (about 10 min)

1. `fcirgb info <one BODY chunk .nc>`: all 16 channels listed; 1 km channels (`vis_*`, `nir_*`) have twice the columns of the 2 km ones; `h=35786400`.
2. `fcirgb render dust <slot folder> -o out --bbox=-20,15,45,50 --res 4`. Check the log for `warning: ... px off the expected y position` (chunk rows disagree with the y coordinates).
3. Open the PNG as an overlay (Xenia, or QGIS using `fcirgb:bounds` from the PNG metadata, EPSG:3857). Coastlines must line up with the base map. A systematic shift or a north/south flip means a geometry assumption is wrong: open an issue with the `fcirgb info` output and a screenshot.
4. Compare with your existing satpy-based output for the same slot: colours near-identical, small differences expected.
5. `fcirgb render natural_color ...` on a daytime slot (needs about 1.2 GB RAM).

## Troubleshooting

| Symptom | Cause |
|---|---|
| `channel ir_87 not found in any of the N input files` | wrong product (HRFI/L2) or only TRAIL files |
| `--bbox` argument error | write `--bbox=-20,15,45,50` with `=` |
| `output would be ... px (> --max-pixels ...)` | raise `--res` or shrink `--bbox` |
| transparent stripes | missing chunks (partial download) |
| `natural_color` mostly black | night side of the disk |
| build: `feature edition2024 is required` | Rust too old; use rustup (1.85+) |
| build: HDF5 not found | install `libhdf5-dev pkg-config`, set `HDF5_DIR`, or `--features static` |

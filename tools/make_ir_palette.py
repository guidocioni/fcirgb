"""One-off: sample satpy's colorized_ir_clouds enhancement (spectral 193.15-253.15 K, greys 253.15-303.15 K) into a lookup table,
so that fcirgb does not need satpy to colour the IR sandwich (src/ir_palette.bin: 3201 RGB triples, float32 little endian, 0..1, for
170.00 .. 330.00 K in 0.05 K steps; outside the palette range the table holds what satpy gives there). Needs satpy; run: python tools/make_ir_palette.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from satpy.enhancements.enhancer import get_enhanced_image

bt = np.arange(170.0, 330.0 + 1e-6, 0.05, dtype=np.float64)
da = xr.DataArray(bt.reshape(1, -1).astype(np.float32), dims=("y", "x"),
                  attrs={"name": "colorized_ir_clouds", "standard_name": "colorized_ir_clouds", "platform_name": "MTG-I1",
                         "sensor": "fci", "start_time": pd.Timestamp("2026-12-16 12:30").to_pydatetime(), "mode": "L",
                         "units": "K", "calibration": "brightness_temperature"})
img = get_enhanced_image(da)
rgb = img.data.clip(0, 1).transpose("y", "x", "bands").values[0, :, :3].astype(np.float32)
print("bands", list(img.data["bands"].values), "shape", rgb.shape)
for t in (180, 200, 220, 240, 253, 260, 280, 300, 320):
    print(t, rgb[int(round((t - 170) / 0.05))])
out = Path(__file__).resolve().parent.parent / "src" / "ir_palette.bin"
out.write_bytes(rgb.astype("<f4").tobytes())
print("wrote", out, out.stat().st_size, "bytes")

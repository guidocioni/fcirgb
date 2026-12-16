"""One-off: the pyspectral Rayleigh table (us-standard, rayleigh_only: what satpy's `rayleigh_corrected` modifier uses) for the three FCI
bands it corrects (vis_04, vis_05, vis_06), at their effective wavelengths (pyspectral's: central wave of the spectral response weighted
by 1/wavelength^4), as little-endian float32 (reflectance fraction), layout [band][sun zenith secant 96][azimuth difference 19][satellite zenith secant 9].
Coordinates (regular): sun zenith secant 1.00 + 0.25 i, azimuth difference 0 + 10 i degrees (the table is read at 180 - the relative azimuth),
satellite zenith secant 1.00 + 0.25 i. Written to src/rayleigh_fci.bin. Needs satpy's pyspectral with its Rayleigh LUT files; run: python tools/make_rayleigh_table.py
"""
from pathlib import Path

import h5py
import numpy as np
from pyspectral.rayleigh import (_get_rsr_wavelength_from_band_name, _get_wavelength_adjusted_lut_rayleigh_reflectance)
from pyspectral.utils import get_rayleigh_lut_dir

lut = get_rayleigh_lut_dir("rayleigh_only") / "rayleigh_lut_us-standard.h5"
arrays = []
for band in ("vis_04", "vis_05", "vis_06"):
    wl_nm = _get_rsr_wavelength_from_band_name("Meteosat-12", "fci", band) * 1000.0
    refl = _get_wavelength_adjusted_lut_rayleigh_reflectance(lut, wl_nm)
    print(band, "effective wavelength nm %.4f" % wl_nm, "table", refl.shape, "range %.4f .. %.4f" % (refl.min(), refl.max()))
    arrays.append(np.asarray(refl, dtype="<f4"))
out = Path(__file__).resolve().parent.parent / "src" / "rayleigh_fci.bin"
out.write_bytes(np.stack(arrays).tobytes())
print("wrote", out, out.stat().st_size, "bytes")

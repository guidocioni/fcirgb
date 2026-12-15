"""Synthetic MTG-FCI-L1C-like chunk files (NetCDF4 groups) with known ground truth.

Mimics the layout fcirgb reads from real files, so the whole pipeline can be tested
(and demoed) without downloading multi-GB EUMETSAT data. The *values* are smooth
analytic fields; the *geometry* is a stripped-down full disk (n x n at 2 km,
2n x 2n at 1 km, split into chunk files).

NOTE: this validates fcirgb against its own understanding of the format. Always also
run it on one real EUMETSAT slot (see docs/DATA.md).

CLI:  python tests/synth_fci.py OUTDIR [--n 240]
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path

import netCDF4 as nc
import numpy as np

A = 6378137.0
RF = 298.257223563
H = 35786400.0
HALF = 0.16  # scan-angle half-width (rad); Earth limb is ~0.1517
AU_KM = 149597870.7

# name: (wavenumber, a, b, base K, gx, gy) for IR/WV  -> BT = base + gx*xn + gy*yn
IR = {
    "ir_38": (2640.0, 0.9990, 0.40, 285.0, 3.0, -2.0),
    "wv_63": (1595.0, 0.9992, 0.30, 235.0, 2.0, -4.0),
    "wv_73": (1375.0, 0.9994, 0.25, 250.0, 2.5, -3.0),
    "ir_87": (1150.0, 0.9996, 0.20, 268.0, 3.0, -3.0),
    "ir_97": (1035.0, 0.9996, 0.22, 262.0, 3.0, -3.5),
    "ir_105": (950.0, 0.9996, 0.35, 275.0, 6.0, -5.0),
    "ir_123": (815.0, 0.9997, 0.30, 274.0, 5.0, -5.5),
}
# name: (cesi, base %, gx, gy) -> reflectance % = base + gx*xn + gy*yn
VIS = {
    "vis_04": (1500.0, 40.0, 12.0, -8.0),
    "vis_05": (1400.0, 38.0, 14.0, -9.0),
    "vis_06": (1000.0, 30.0, 20.0, -10.0),
    "vis_08": (950.0, 35.0, 15.0, -12.0),
    "nir_16": (230.0, 25.0, 10.0, -8.0),
}
C1, C2 = 1.19104e-5, 1.43877
SED_KM = AU_KM * 1.01


@dataclass
class ChannelTruth:
    x0: float
    dx: float
    y0: float
    dy: float
    values: np.ndarray  # calibrated (K or %), NaN where counts == fill


@dataclass
class Truth:
    channels: dict[str, ChannelTruth] = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)


def _bt_to_rad(bt, vc, a, b):
    return C1 * vc**3 / (np.exp(C2 * vc / (a * bt + b)) - 1.0)


def _rad_to_bt(rad, vc, a, b):
    return C2 * vc / (a * np.log(1.0 + C1 * vc**3 / rad)) - b / a


def make_slot(
    outdir,
    start="20260620120000",
    cycle=70,
    n=120,
    nchunks=4,
    row_base=1,
    y_ascending=False,
    channels=None,
    fill_patch=True,
    trail=True,
    hrfi=False,
) -> Truth:
    """Write one slot. `n` = columns of 2 km channels (1 km channels get 2n).

    hrfi=True writes the HRFI product instead: groups `data/<ch>_hr`, VIS/NIR at 500 m (4n)
    and IR at 1 km (2n), "HRFI" in the file names.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    chans = list(channels) if channels else (["vis_06", "ir_38", "ir_105"] if hrfi else list(IR) + list(VIS))
    grp = "_hr" if hrfi else ""
    truth = Truth()

    geom = {}
    for ch in chans:
        nn = (2 * n if ch in VIS else n) * (2 if hrfi else 1)
        d = 2 * HALF / nn
        x0 = -HALF + d / 2
        if y_ascending:
            y0, dy = -HALF + d / 2, d
        else:
            y0, dy = HALF - d / 2, -d
        xs = x0 + np.arange(nn) * d
        ys = y0 + np.arange(nn) * dy
        xx, yy = np.meshgrid(xs, ys)
        xn, yn = xx / 0.15, yy / 0.15
        if ch in IR:
            vc, a, b, base, gx, gy = IR[ch]
            vc, a, b = (float(np.float32(v)) for v in (vc, a, b))  # file stores float32
            bt = base + gx * xn + gy * yn
            rad = _bt_to_rad(bt, vc, a, b)
        else:
            cesi, base, gx, gy = VIS[ch]
            cesi = float(np.float32(cesi))
            refl = base + gx * xn + gy * yn
            rad = refl * cesi / (100.0 * np.pi * (SED_KM / AU_KM) ** 2)
        scale = (rad.max() - rad.min()) / 60000.0
        offset = float(rad.min())
        counts = np.round((rad - offset) / scale).astype(np.uint16)
        if fill_patch:
            counts[nn // 2 - 2 : nn // 2 + 2, nn // 2 - 2 : nn // 2 + 2] = 65535
        rad_q = counts.astype(np.float64) * scale + offset
        if ch in IR:
            vals = _rad_to_bt(rad_q, vc, a, b)
        else:
            vals = 100.0 * rad_q * np.pi * (SED_KM / AU_KM) ** 2 / cesi
        vals = np.where(counts == 65535, np.nan, vals)
        geom[ch] = dict(nn=nn, d=d, x0=x0, y0=y0, dy=dy, scale=scale, offset=offset, counts=counts)
        truth.channels[ch] = ChannelTruth(x0, d, y0, dy, vals)

    for k in range(nchunks):
        creation = f"{start[:12]}{30 + k:02d}"
        end = f"{start[:12]}57"
        name = (
            f"W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-{'HRFI' if hrfi else 'FDHSI'}-FD--CHK-BODY--L2P-NC4E_C_EUMT_"
            f"{creation}_IDPFI_OPE_{start}_{end}_N__T_{cycle:04d}_{k + 1:04d}.nc"
        )
        path = outdir / name
        ds = nc.Dataset(path, "w", format="NETCDF4")
        data = ds.createGroup("data")
        p = data.createVariable("mtg_geos_projection", "i4", ())
        p.perspective_point_height = H
        p.semi_major_axis = A
        p.inverse_flattening = RF
        p.longitude_of_projection_origin = 0.0
        p.sweep_angle_axis = "y"
        p[...] = 0
        st = ds.createGroup("state/celestial")
        st.createDimension("n", 2)
        esd = st.createVariable("earth_sun_distance", "f8", ("n",))
        esd[:] = SED_KM
        for ch in chans:
            g = ds.createGroup(f"data/{ch}{grp}/measured")
            gm = geom[ch]
            nn = gm["nn"]
            rows = nn // nchunks
            r0, r1 = k * rows, (k + 1) * rows if k < nchunks - 1 else nn
            g.createDimension("y", r1 - r0)
            g.createDimension("x", nn)
            vx = g.createVariable("x", "i2", ("x",))
            vx.set_auto_maskandscale(False)
            vx.scale_factor, vx.add_offset = -gm["d"], -gm["x0"]  # real FCI files: x sign opposite to CGMS east-positive
            vx[:] = np.arange(nn, dtype="i2")
            vy = g.createVariable("y", "i2", ("y",))
            vy.set_auto_maskandscale(False)
            vy.scale_factor, vy.add_offset = gm["dy"], gm["y0"]
            vy[:] = np.arange(r0, r1, dtype="i2")
            er = g.createVariable("effective_radiance", "u2", ("y", "x"), fill_value=65535)
            er.set_auto_maskandscale(False)
            er.scale_factor, er.add_offset = gm["scale"], gm["offset"]
            er.valid_range = np.array([0, 65534], dtype="u2")
            er[:, :] = gm["counts"][r0:r1, :]
            for nm, dt, val in (
                ("start_position_row", "i4", r0 + row_base),
                ("end_position_row", "i4", r1 - 1 + row_base),
            ):
                v = g.createVariable(nm, dt, ())
                v[...] = val
            if ch in IR:
                vc, a, b, *_ = IR[ch]
                for nm, val in (
                    ("radiance_to_bt_conversion_coefficient_wavenumber", vc),
                    ("radiance_to_bt_conversion_coefficient_a", a),
                    ("radiance_to_bt_conversion_coefficient_b", b),
                    ("radiance_to_bt_conversion_constant_c1", C1),
                    ("radiance_to_bt_conversion_constant_c2", C2),
                ):
                    v = g.createVariable(nm, "f4", ())
                    v[...] = val
            else:
                v = g.createVariable("channel_effective_solar_irradiance", "f4", ())
                v[...] = VIS[ch][0]
        ds.close()
        truth.files.append(path)

    if trail:  # real slots also contain a TRAIL chunk without image data
        tname = name.replace("CHK-BODY", "CHK-TRAIL").replace(f"_{nchunks:04d}.nc", f"_{nchunks + 1:04d}.nc")
        ds = nc.Dataset(outdir / tname, "w", format="NETCDF4")
        ds.createGroup("state/celestial")
        ds.close()
        truth.files.append(outdir / tname)
    return truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--n", type=int, default=240)
    args = ap.parse_args()
    t = make_slot(args.outdir, n=args.n)
    print(f"wrote {len(t.files)} files to {args.outdir}")

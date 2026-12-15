"""Independent reference implementation (numpy + pyproj) of fcirgb's render pipeline."""
import numpy as np
from pyproj import Transformer

from synth_fci import A, H, RF

R = 6378137.0
RECIPES = {
    "dust": [(("ir_123", "ir_105"), -7.1, 2.4, 1.0), (("ir_105", "ir_87"), 0.2, 12.7, 2.5), (("ir_105",), 260.9, 289, 1.0)],
    "airmass": [(("wv_63", "wv_73"), -23.8, 1.4, 1.0), (("ir_97", "ir_105"), -39.7, 4.1, 1.0), (("wv_63",), 244.5, 209.4, 1.0)],
    "natural_color": [(("nir_16",), 0, 100, 1.0), (("vis_08",), 0, 100, 1.0), (("vis_06",), 0, 100, 1.0)],
}

def _sig(x):
    return 1.0 / (1.0 + np.exp(-8.0 * (x - 0.5)))


def _tcg(v):
    return np.clip(v / 110.0, 0, 1) ** (1 / 2.3)


CUSTOM = {
    "snow": lambda g: [
        stretch(g("vis_08"), 0, 100, 1.7),
        stretch(g("nir_16"), 0, 70, 1.7),
        stretch(np.clip((g("ir_38") - 270.0) * 0.5, 0, 30), 0, 30, 1.7),
    ],
    "true_color": lambda g: [
        stretch(_sig(_tcg(g("vis_06"))), 0, 1, 1.0),
        stretch(_sig((0.85 * np.clip(g("vis_05") / 110, 0, 1) + 0.15 * np.clip(g("vis_08") / 110, 0, 1)) ** (1 / 2.3)), 0, 1, 1.0),
        stretch(_sig(_tcg(g("vis_04"))), 0, 1, 1.0),
    ],
}

_T = Transformer.from_crs(
    "EPSG:4326",
    f"+proj=geos +h={H} +a={A} +rf={RF} +lon_0=0 +sweep=y +units=m +no_defs",
    always_xy=True,
)


def mercator_centres(bounds, w, h):
    west, south, east, north = bounds
    x0 = R * np.radians(west)
    x1 = R * np.radians(east)
    y1 = R * np.log(np.tan(np.pi / 4 + np.radians(north) / 2))
    res = (x1 - x0) / w
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y1 - (np.arange(h) + 0.5) * res
    lon = np.degrees(xs / R)[None, :].repeat(h, 0)
    lat = np.degrees(2 * np.arctan(np.exp(ys / R)) - np.pi / 2)[:, None].repeat(w, 1)
    return lon, lat


def stretch(v, lo, hi, gamma):
    t = np.clip((v - lo) / (hi - lo), 0, 1) ** (1.0 / gamma)
    return np.floor(t * 255 + 0.5)


def nearest(ct, x, y):
    c = np.round((x - ct.x0) / ct.dx)
    r = np.round((y - ct.y0) / ct.dy)
    ok = (c >= 0) & (r >= 0) & (c < ct.values.shape[1]) & (r < ct.values.shape[0])
    out = np.full(x.shape, np.nan)
    out[ok] = ct.values[r[ok].astype(int), c[ok].astype(int)]
    return out


def render(truth, name, bounds, w, h):
    lon, lat = mercator_centres(bounds, w, h)
    xm, ym = _T.transform(lon, lat, errcheck=False)
    vis = np.isfinite(xm) & np.isfinite(ym) & (np.abs(xm) < 1e12)
    x = np.where(vis, xm / H, np.nan)
    y = np.where(vis, ym / H, np.nan)
    rgba = np.zeros((h, w, 4), dtype=float)
    ok = vis.copy()
    if name in CUSTOM:
        arrs = CUSTOM[name](lambda c: nearest(truth.channels[c], x, y))
        for k, a in enumerate(arrs):
            ok &= np.isfinite(a)
            rgba[..., k] = np.nan_to_num(a)
        rgba[..., 3] = np.where(ok, 255, 0)
        return rgba, ok
    for k, (chs, lo, hi, g) in enumerate(RECIPES[name]):
        v = nearest(truth.channels[chs[0]], x, y)
        if len(chs) == 2:
            v = v - nearest(truth.channels[chs[1]], x, y)
        ok &= np.isfinite(v)
        rgba[..., k] = stretch(np.nan_to_num(v), lo, hi, g)
    rgba[..., 3] = np.where(ok, 255, 0)
    return rgba, ok

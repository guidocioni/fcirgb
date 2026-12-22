"""fcirgb — MTG FCI Level-1c chunk files -> georeferenced RGB composites and calibrated channels.

The fast Rust engine of the ``fcirgb`` command line tool, callable from Python.

Quick start::

    import fcirgb

    scene = fcirgb.render("dust,ir_105", "path/to/slot", bbox=(10, 30, 45, 50), res=2)
    rgba = scene["dust"].data        # numpy uint8, (height, width, 4), alpha 0 = no data
    bt = scene["ir_105"].data        # numpy float32, (height, width), Kelvin, NaN = no data
    scene.grid.crs                   # "EPSG:3857"
    lon, lat = scene.grid.lonlat()   # pixel-centre coordinates

    # Or write PNG / GeoTIFF / GIF files exactly like the CLI:
    fcirgb.render_to_files("dust,airmass", "path/to/slot", out_dir="out", coastlines=True)

See docs/PYTHON.md for the full guide.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from . import _fcirgb
from ._fcirgb import CHANNELS, FcirgbError, __version__

__all__ = [
    "CHANNELS",
    "FcirgbError",
    "GridInfo",
    "Product",
    "Recipe",
    "Scene",
    "Slot",
    "__version__",
    "find_slots",
    "info",
    "iter_render",
    "lonlat_to_scan",
    "main",
    "recipes",
    "render",
    "render_to_files",
    "scan_to_lonlat",
]

PathLike = Union[str, "os.PathLike[str]"]
Inputs = Union[PathLike, Sequence[PathLike]]
Color = Union[str, Sequence[int]]

_MERC_R = 6378137.0


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Recipe:
    """One RGB composite recipe."""

    name: str
    description: str
    daytime: bool
    """Uses solar (VIS/NIR) channels: dark on the night side unless ``sunz`` / ``night`` are used."""
    channels: tuple[str, ...]


@dataclass(frozen=True)
class Slot:
    """One 10-minute repeat cycle (a set of chunk files)."""

    key: str
    start: Optional[str]
    """Start time "YYYYMMDDhhmmss" (UTC) from the EUMETSAT file names, or None."""
    timestamp: str
    """"YYYYMMDDThhmmss", as used in output file names."""
    files: tuple[str, ...]


@dataclass(frozen=True)
class GridInfo:
    """The output grid: projection, size and georeferencing of every product of a scene."""

    proj: str
    """"merc" (EPSG:3857), "latlon" (EPSG:4326) or "geos" (satellite view)."""
    crs: str
    """"EPSG:3857", "EPSG:4326" or a PROJ string for the geostationary view."""
    width: int
    height: int
    geotransform: tuple[float, float, float, float, float, float]
    """GDAL geotransform in CRS units (metres for merc/geos, degrees for latlon)."""
    extent: tuple[float, float, float, float]
    """Outer edges in CRS units: xmin, ymin, xmax, ymax."""
    bounds: Optional[tuple[float, float, float, float]]
    """Outer edges in lon/lat degrees (W, S, E, N); None for geos."""
    geos: tuple[float, float, float, float]
    """Geostationary projection of the data: (h, a, b, lon0) in metres / degrees."""

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def transform(self):
        """The geotransform as an ``affine.Affine`` (what rasterio/rioxarray expect)."""
        from affine import Affine  # installed with rasterio

        return Affine.from_gdal(*self.geotransform)

    @property
    def imshow_extent(self) -> tuple[float, float, float, float]:
        """(left, right, bottom, top) in CRS units, for ``matplotlib.pyplot.imshow(extent=...)``."""
        x0, y0, x1, y1 = self.extent
        return (x0, x1, y0, y1)

    def x(self) -> np.ndarray:
        """Column centres in CRS units (1-D, length ``width``)."""
        gt = self.geotransform
        return gt[0] + (np.arange(self.width) + 0.5) * gt[1]

    def y(self) -> np.ndarray:
        """Row centres in CRS units (1-D, length ``height``, north first)."""
        gt = self.geotransform
        return gt[3] + (np.arange(self.height) + 0.5) * gt[5]

    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        """Longitude and latitude (degrees) of every pixel centre, two (height, width) arrays.

        For geos grids, pixels that do not see the Earth are NaN.
        """
        x, y = self.x(), self.y()
        if self.proj == "latlon":
            lon, lat = np.meshgrid(x, y)
        elif self.proj == "merc":
            lon1 = np.degrees(x / _MERC_R)
            lat1 = np.degrees(2.0 * np.arctan(np.exp(y / _MERC_R)) - np.pi / 2.0)
            lon, lat = np.meshgrid(lon1, lat1)
        else:
            h, a, b, lon0 = self.geos
            xx, yy = np.meshgrid(x / h, y / h)
            lon, lat = scan_to_lonlat(xx, yy, lon0, h=h, a=a, b=b)
        return np.ascontiguousarray(lon), np.ascontiguousarray(lat)

    def rowcol(self, lon, lat):
        """Pixel (row, col) containing each lon/lat point (degrees); -1 where outside the grid
        or not seen by the satellite. Scalars give ints, arrays give int64 arrays.

        Example: ``r, c = grid.rowcol(23.7, 40.6); value = scene["ir_105"].data[r, c]``
        """
        scalar = np.isscalar(lon) and np.isscalar(lat)
        lon, lat = np.broadcast_arrays(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
        if self.proj == "latlon":
            x, y = lon, lat
        elif self.proj == "merc":
            with np.errstate(invalid="ignore", divide="ignore"):
                x = np.radians(lon) * _MERC_R
                y = _MERC_R * np.log(np.tan(np.pi / 4.0 + np.radians(lat) / 2.0))
        else:
            h, a, b, lon0 = self.geos
            sx, sy = lonlat_to_scan(lon, lat, lon0, h=h, a=a, b=b)
            x, y = np.asarray(sx) * h, np.asarray(sy) * h
        gt = self.geotransform
        with np.errstate(invalid="ignore"):
            col = np.floor((x - gt[0]) / gt[1])
            row = np.floor((y - gt[3]) / gt[5])
        bad = ~(np.isfinite(col) & np.isfinite(row)) | (col < 0) | (row < 0) | (col >= self.width) | (row >= self.height)
        row = np.where(bad, -1, row).astype(np.int64)
        col = np.where(bad, -1, col).astype(np.int64)
        return (int(row), int(col)) if scalar else (row, col)


@dataclass(frozen=True, eq=False)
class Product:
    """One rendered product: an RGB composite or a calibrated channel."""

    name: str
    """"dust", "natural_color+night_microphysics", "ir_105", ..."""
    data: np.ndarray
    """RGB: uint8 (height, width, 4), alpha 0 = no data. Channel: float32 (height, width), NaN = no data."""
    units: Optional[str]
    """Channels only: "brightness temperature K" or "reflectance %"."""
    grid: GridInfo
    timestamp: str

    @property
    def is_rgb(self) -> bool:
        return self.data.ndim == 3

    @property
    def valid(self) -> np.ndarray:
        """Boolean (height, width) mask of pixels with data."""
        return self.data[..., 3] > 0 if self.is_rgb else np.isfinite(self.data)

    def to_xarray(self):
        """An ``xarray.DataArray`` with x/y coordinates in CRS units and the CRS in ``attrs``."""
        import xarray as xr

        coords: dict[str, Any] = {"y": self.grid.y(), "x": self.grid.x()}
        dims: tuple[str, ...] = ("y", "x")
        if self.is_rgb:
            dims = ("y", "x", "band")
            coords["band"] = ["r", "g", "b", "a"]
        attrs = {
            "crs": self.grid.crs,
            "geotransform": self.grid.geotransform,
            "composite": self.name,
            "slot": self.timestamp,
            "fcirgb_version": __version__,
        }
        if self.units:
            attrs["units"] = self.units
        return xr.DataArray(self.data, dims=dims, coords=coords, name=self.name, attrs=attrs)


@dataclass(frozen=True, eq=False)
class Scene(Mapping[str, Product]):
    """All products of one slot on one grid. Behaves like a dict: ``scene["dust"]``."""

    slot: str
    start: Optional[str]
    timestamp: str
    grid: GridInfo
    products: dict[str, Product] = field(repr=False)
    stats: dict[str, Any] = field(repr=False)
    """Read statistics: seconds, chunks read / skipped, compressed MiB, HRFI channels."""

    def __getitem__(self, name: str) -> Product:
        return self.products[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.products)

    def __len__(self) -> int:
        return len(self.products)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def recipes() -> list[Recipe]:
    """All RGB composites (as ``fcirgb recipes``)."""
    return [Recipe(n, d, day, tuple(ch)) for n, d, day, ch in _fcirgb.recipes()]


def info(path: PathLike) -> str:
    """Channels, shapes, projection, storage and read path of one .nc file (as ``fcirgb info``)."""
    return _fcirgb.info(os.fspath(path))


def _input_list(inputs: Inputs) -> list[str]:
    if isinstance(inputs, (str, os.PathLike)):
        inputs = [inputs]
    out = []
    for p in inputs:
        s = os.fspath(p)
        out.append("./" + s if s.startswith("-") else s)  # never mistaken for an option
    if not out:
        raise FcirgbError("no input files or directories provided")
    return out


def find_slots(inputs: Inputs) -> list[Slot]:
    """The slots in ``inputs`` (files and/or folders, searched recursively), in time order."""
    return [
        Slot(d["key"], d["start"], d["timestamp"], tuple(d["files"]))
        for d in _fcirgb.find_slots(_input_list(inputs))
    ]


def _pairwise(fn, u, v, lon0, h, a, b):
    """Calls a native (u, v) -> (p, q) mapping with scalars or broadcastable arrays."""
    scalar = np.isscalar(u) and np.isscalar(v)
    u, v = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    shape = u.shape
    p, q = fn(np.ascontiguousarray(u).ravel(), np.ascontiguousarray(v).ravel(), lon0, h, a, b)
    if scalar:
        return float(p[0]), float(q[0])
    return p.reshape(shape), q.reshape(shape)


def lonlat_to_scan(lon, lat, lon0: float = 0.0, *, h=None, a=None, b=None):
    """lon/lat (degrees) -> geostationary scan angles x, y (radians; east and north positive).

    Accepts scalars or arrays (broadcast against each other). Points the satellite cannot see
    give NaN. Defaults: MTG at ``lon0`` (h = 35786400 m, WGS84 ellipsoid); override with h, a, b.
    """
    return _pairwise(_fcirgb.lonlat_to_scan, lon, lat, lon0, h, a, b)


def scan_to_lonlat(x, y, lon0: float = 0.0, *, h=None, a=None, b=None):
    """Geostationary scan angles x, y (radians) -> lon/lat (degrees); NaN off the Earth."""
    return _pairwise(_fcirgb.scan_to_lonlat, x, y, lon0, h, a, b)


def _color(c: Color) -> str:
    if isinstance(c, str):
        return c
    c = [int(v) for v in c]
    if len(c) not in (3, 4) or not all(0 <= v <= 255 for v in c):
        raise FcirgbError(f"bad colour {c!r}: use a name, '#RRGGBB[AA]' or (r, g, b[, a]) with 0..255")
    return "#" + "".join(f"{v:02x}" for v in c)


def _nums(v, n: int, what: str) -> str:
    v = list(v)
    if len(v) != n:
        raise FcirgbError(f"{what} needs {n} numbers, got {len(v)}")
    return ",".join(repr(float(x)) for x in v)


def _what(what: Union[str, Sequence[str]]) -> str:
    return what if isinstance(what, str) else ",".join(what)


def _common_args(
    proj: str = "merc",
    bbox: Optional[Sequence[float]] = None,
    res: Union[float, str, None] = None,
    resample: str = "nearest",
    sunz: bool = False,
    sunz_reduce: bool = False,
    rayleigh: bool = False,
    sat_pos: Optional[Sequence[float]] = None,
    night: Optional[str] = None,
    twilight: Optional[Sequence[float]] = None,
    sun_offset: Optional[float] = None,
    sun_ref: Optional[str] = None,
    shift: Optional[Sequence[float]] = None,
    extent: Optional[Sequence[float]] = None,
    coastlines: Union[bool, Color] = False,
    borders: Union[bool, Color] = False,
    grid: Union[bool, float] = False,
    grid_color: Optional[Color] = None,
    lines: Union[PathLike, Sequence[PathLike], None] = None,
    lines_color: Optional[Color] = None,
    line_width: Optional[float] = None,
    overlay_detail: Optional[str] = None,
    label: Union[bool, str] = False,
    label_color: Optional[Color] = None,
    hrfi: bool = True,
    flip_x: bool = True,
    crop: bool = True,
    max_pixels: Optional[int] = None,
    threads: Optional[int] = None,
) -> list[str]:
    a = [f"--proj={proj}", f"--resample={resample}"]
    if bbox is not None:
        a.append("--bbox=" + _nums(bbox, 4, "bbox"))
    if res is not None:
        a.append(f"--res={res}")  # number = km; "2.5km", "0.05deg", "native"
    if sunz_reduce:
        a.append("--sunz-reduce")
    elif sunz:
        a.append("--sunz")
    if rayleigh:
        a.append("--rayleigh")
    if sat_pos is not None:
        a.append("--sat-pos=" + _nums(sat_pos, 3, "sat_pos"))
    if night:
        a.append(f"--night={night}")
    if twilight is not None:
        a.append("--twilight=" + _nums(twilight, 2, "twilight"))
    if sun_offset is not None:
        a.append(f"--sun-offset={sun_offset}")
    if sun_ref is not None:
        a.append(f"--sun-ref={sun_ref}")
    if shift is not None:
        a.append("--shift=" + _nums(shift, 2, "shift"))
    if extent is not None:
        a.append("--geos-extent=" + _nums(extent, 4, "extent"))
    for flag, v in (("--coastlines", coastlines), ("--borders", borders)):
        if v is True:
            a.append(flag)
        elif v:
            a.append(f"{flag}={_color(v)}")
    if grid is True:
        a.append("--grid")
    elif grid:
        a.append(f"--grid={float(grid)}")
    if grid_color is not None:
        a.append(f"--grid-color={_color(grid_color)}")
    if lines is not None:
        for f in [lines] if isinstance(lines, (str, os.PathLike)) else lines:
            a.append(f"--lines={os.fspath(f)}")
    if lines_color is not None:
        a.append(f"--lines-color={_color(lines_color)}")
    if line_width is not None:
        a.append(f"--line-width={float(line_width)}")
    if overlay_detail is not None:
        a.append(f"--overlay-detail={overlay_detail}")
    if label is True:
        a.append("--label")
    elif label:
        a.append(f"--label={label}")
    if label_color is not None:
        a.append(f"--label-color={_color(label_color)}")
    if not hrfi:
        a.append("--no-hrfi")
    if not flip_x:
        a.append("--no-flip-x")
    if not crop:
        a.append("--no-crop")
    if max_pixels is not None:
        a.append(f"--max-pixels={int(max_pixels)}")
    if threads:
        a.append(f"--threads={int(threads)}")
    return a


def _pick_slot(inputs: Inputs, slot) -> list[str]:
    if isinstance(slot, Slot):
        return list(slot.files)
    slots = find_slots(inputs)
    if slot is None:
        if len(slots) != 1:
            keys = ", ".join(s.timestamp for s in slots)
            raise FcirgbError(
                f"the inputs hold {len(slots)} slots ({keys}); choose one with slot=<index or timestamp>, "
                "or use fcirgb.iter_render() to go through all of them"
            )
        return list(slots[0].files)
    if isinstance(slot, int):
        return list(slots[slot].files)
    for s in slots:
        if slot in (s.key, s.start, s.timestamp):
            return list(s.files)
    raise FcirgbError(f"slot {slot!r} not found; available: {', '.join(s.timestamp for s in slots)}")


def _scene(d: dict) -> Scene:
    g = d["grid"]
    grid = GridInfo(
        proj=g["proj"],
        crs=g["crs"],
        width=g["width"],
        height=g["height"],
        geotransform=tuple(g["geotransform"]),
        extent=tuple(g["extent"]),
        bounds=tuple(g["bounds"]) if g["bounds"] is not None else None,
        geos=tuple(g["geos"]),
    )
    products = {
        p["name"]: Product(p["name"], p["data"], p["units"], grid, d["timestamp"]) for p in d["products"]
    }
    return Scene(d["slot"], d["start"], d["timestamp"], grid, products, d["stats"])


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render(
    what: Union[str, Sequence[str]],
    inputs: Inputs,
    *,
    slot: Union[int, str, Slot, None] = None,
    verbose: bool = False,
    land_mask: Optional[np.ndarray] = None,
    **options: Any,
) -> Scene:
    """Render one slot into NumPy arrays.

    Parameters
    ----------
    what
        Composites and/or channels: ``"dust"``, ``"dust,airmass"``, ``["natural_color", "ir_105"]``.
        See :func:`recipes` and :data:`CHANNELS`.
    inputs
        A folder, a .nc file, or a list of them (folders are searched recursively).
    slot
        Which slot, when ``inputs`` hold several: an index, a timestamp ("20260620T120000" or
        "20260620120000") or a :class:`Slot`. Not needed for a single slot.
    verbose
        Print the CLI's progress lines and notes on stderr.
    land_mask
        Boolean (height, width) of the output grid, True over land: needed by ``geo_color``.
    **options
        The ``fcirgb render`` options as keyword arguments:

        proj ("merc" | "latlon" | "geos"), bbox ((W, S, E, N) degrees),
        res (number = km, or "2.5km", "0.05deg", "native"), resample ("nearest" | "bilinear"),
        sunz (bool), night (composite name), twilight ((lo, hi) degrees),
        coastlines / borders (True or a colour), grid (True or step in degrees), grid_color,
        lines (GeoJSON path or list), lines_color, line_width, overlay_detail ("50m" | "10m"),
        label (True or a template), label_color, hrfi (bool), flip_x (bool), crop (bool),
        max_pixels (int), threads (int).

        Colours: a name ("yellow"), "#RRGGBB[AA]" or an (r, g, b[, a]) tuple.

    Returns
    -------
    Scene
        ``scene[name].data`` is uint8 (H, W, 4) RGBA for composites (overlays drawn on top),
        float32 (H, W) for channels (K or %, NaN = no data); ``scene.grid`` is the georeferencing.
    """
    files = _pick_slot(inputs, slot)
    # --format=tif only lifts the CLI's "channels need GeoTIFF" check; nothing is written here.
    args = [_what(what), *_input_list(files), "--format=tif", *_common_args(**options)]
    return _scene(_fcirgb.render_arrays(args, not verbose, land_mask))


def iter_render(what: Union[str, Sequence[str]], inputs: Inputs, **kwargs: Any) -> Iterator[Scene]:
    """Render every slot in ``inputs``, in time order, one :class:`Scene` at a time.

    Same keyword arguments as :func:`render` (except ``slot``). Only one slot is in memory at once.
    """
    for s in find_slots(inputs):
        yield render(what, inputs, slot=s, **kwargs)


def render_to_files(
    what: Union[str, Sequence[str]],
    inputs: Inputs,
    *,
    out_dir: PathLike = "fcirgb_out",
    format: str = "png",
    world_file: bool = False,
    compress: Optional[str] = None,
    name_template: Optional[str] = None,
    seq_start: Optional[int] = None,
    seq_width: Optional[int] = None,
    overwrite: bool = False,
    animation: Optional[str] = None,
    fps: Optional[float] = None,
    frames: bool = True,
    verbose: bool = True,
    **options: Any,
) -> list[Path]:
    """Write PNG / GeoTIFF / GIF / MP4 files exactly like ``fcirgb render`` (every slot in ``inputs``).

    Takes the keyword options of :func:`render`, plus:
    out_dir, format ("png" | "tif"), world_file, compress ("fast" | "default" | "best"),
    name_template, seq_start, seq_width, overwrite, animation (None | "gif" | "mp4"), fps,
    frames (False = only the animation, no single images).

    Returns the paths written (images, then animations).
    """
    a = [_what(what), *_input_list(inputs), f"--out-dir={os.fspath(out_dir)}", f"--format={format}"]
    a += _common_args(**options)
    if world_file:
        a.append("--world-file")
    if compress is not None:
        a.append(f"--compress={compress}")
    if name_template is not None:
        a.append(f"--name-template={name_template}")
    if seq_start is not None:
        a.append(f"--seq-start={int(seq_start)}")
    if seq_width is not None:
        a.append(f"--seq-width={int(seq_width)}")
    if overwrite:
        a.append("--overwrite")
    if animation is not None:
        if animation not in ("gif", "mp4"):
            raise FcirgbError("animation must be 'gif' or 'mp4'")
        a.append(f"--{animation}")
    if fps is not None:
        a.append(f"--fps={float(fps)}")
    if not frames:
        a.append("--no-frames")
    return [Path(p) for p in _fcirgb.render_files(a, not verbose)]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The ``fcirgb`` command line (installed as a console script by pip)."""
    args = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.flush()
    return _fcirgb.cli_main(["fcirgb", *args])

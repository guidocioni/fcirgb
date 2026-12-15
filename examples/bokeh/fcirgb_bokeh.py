"""Small helpers to show fcirgb results in Bokeh (shared by the examples in this folder).

* RGBA composites -> ``image_rgba`` (Bokeh wants one uint32 per pixel, rows from the bottom).
* Channels       -> ``image`` with a colour mapper and colour bar, NaN transparent.
* Web-Mercator grids are in EPSG:3857 metres, the CRS of Bokeh's map tiles, so a basemap
  can go underneath with no conversion.
"""

from __future__ import annotations

import numpy as np
from bokeh.models import ColorBar, ColumnDataSource, CustomJSHover, HoverTool, LinearColorMapper
from bokeh.palettes import Greys256, Inferno256, Turbo256, Viridis256
from bokeh.plotting import figure

import fcirgb

PALETTES = {"greys": Greys256, "inferno": Inferno256, "viridis": Viridis256, "turbo": Turbo256}

# Basemaps that need no API key (any xyzservices name works: "OpenStreetMap Mapnik", ...).
DEFAULT_TILES = "Esri.WorldGrayCanvas"


def _lonlat_formatters() -> dict:
    """EPSG:3857 metres -> degrees, computed in the browser (new models for every plot)."""
    lon = CustomJSHover(code="return (value / 6378137 * 180 / Math.PI).toFixed(3) + '°'")
    lat = CustomJSHover(
        code="return ((2 * Math.atan(Math.exp(value / 6378137)) - Math.PI / 2) * 180 / Math.PI).toFixed(3) + '°'"
    )
    return {"$x": lon, "$y": lat}


def rgba_to_bokeh(rgba: np.ndarray) -> np.ndarray:
    """(H, W, 4) uint8, row 0 = north  ->  (H, W) uint32 for image_rgba, row 0 = south."""
    flipped = np.ascontiguousarray(rgba[::-1])
    return flipped.view(np.uint32).reshape(rgba.shape[:2])


def channel_to_bokeh(data: np.ndarray) -> np.ndarray:
    """(H, W) float32, row 0 = north -> row 0 = south (Bokeh draws images from the bottom)."""
    return np.ascontiguousarray(data[::-1])


def placement(grid: fcirgb.GridInfo) -> dict:
    """x, y, dw, dh of the image in CRS units (metres for merc / geos, degrees for latlon)."""
    x0, y0, x1, y1 = grid.extent
    return {"x": [x0], "y": [y0], "dw": [x1 - x0], "dh": [y1 - y0]}


def image_source(scene: fcirgb.Scene, name: str, extra_channels=()) -> ColumnDataSource:
    """A ColumnDataSource with the image of product `name` (and, for hover, channel values)."""
    prod = scene[name]
    data = placement(scene.grid)
    data["image"] = [rgba_to_bokeh(prod.data) if prod.is_rgb else channel_to_bokeh(prod.data)]
    # Extra image-shaped columns: Bokeh's hover reads them at the pixel under the mouse.
    for ch in extra_channels:
        data[ch] = [channel_to_bokeh(scene[ch].data)]
    return ColumnDataSource(data)


def map_figure(grid: fcirgb.GridInfo, *, title="", tiles: str | None = DEFAULT_TILES, **kw):
    """A figure in the grid's CRS. Merc grids get lon/lat axis labels and (optionally) map tiles."""
    x0, y0, x1, y1 = grid.extent
    opts = dict(
        title=title,
        x_range=(x0, x1),
        y_range=(y0, y1),
        match_aspect=True,
        tools="pan,wheel_zoom,box_zoom,reset,save",
        active_scroll="wheel_zoom",
        sizing_mode="stretch_both",
    )
    if grid.proj == "merc":
        opts.update(x_axis_type="mercator", y_axis_type="mercator")
    opts.update(kw)
    p = figure(**opts)
    if grid.proj == "merc" and tiles:
        p.add_tile(tiles, retina=True)
    p.grid.visible = False
    return p


def lonlat_tooltips(grid: fcirgb.GridInfo):
    """Tooltip rows + formatters that show the mouse position in degrees."""
    if grid.proj == "merc":
        return [("lon", "$x{custom}"), ("lat", "$y{custom}")], _lonlat_formatters()
    if grid.proj == "latlon":
        return [("lon", "$x{0.000}°"), ("lat", "$y{0.000}°")], {}
    return [("lon", "$x{custom}"), ("lat", "$y{custom}")], _geos_formatters(grid)


def _geos_formatters(grid: fcirgb.GridInfo) -> dict:
    """Geostationary metres -> lon/lat in the browser (same formula as fcirgb's scan_to_lonlat)."""
    h, a, b, lon0 = grid.geos
    body = f"""
        const h = {h}, a = {a}, b = {b}, lon0 = {lon0}, hs = h + a;
        const x = special_vars.x / h, y = special_vars.y / h;
        const sx = Math.sin(x), cx = Math.cos(x), sy = Math.sin(y), cy = Math.cos(y);
        const ab = (a * a) / (b * b), k = cy * cy + ab * sy * sy, t = hs * cx * cy;
        const disc = t * t - k * (hs * hs - a * a);
        if (disc < 0) return "off disk";
        const sn = (t - Math.sqrt(disc)) / k;
        const s1 = hs - sn * cx * cy, s2 = sn * sx * cy, s3 = sn * sy;
        const lon = lon0 + Math.atan2(s2, s1) * 180 / Math.PI;
        const lat = Math.atan(ab * s3 / Math.sqrt(s1 * s1 + s2 * s2)) * 180 / Math.PI;
    """
    return {
        "$x": CustomJSHover(code=body + "return lon.toFixed(3) + '°';"),
        "$y": CustomJSHover(code=body + "return lat.toFixed(3) + '°';"),
    }


def channel_format(units: str | None) -> str:
    return "{0.1} K" if units and units.startswith("brightness") else "{0.1} %"


def add_rgb(p, scene, name, *, alpha=1.0, hover_channels=True):
    """Draws composite `name`. Hover shows lon/lat and the composite's input channels."""
    recipe = next((r for r in fcirgb.recipes() if r.name == name.split("+")[0]), None)
    chans = [c for c in (recipe.channels if recipe else ()) if c in scene] if hover_channels else []
    src = image_source(scene, name, chans)
    r = p.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=src, global_alpha=alpha)
    rows, fmts = lonlat_tooltips(scene.grid)
    rows += [(c, f"@{c}{channel_format(scene[c].units)}") for c in chans]
    p.add_tools(HoverTool(renderers=[r], tooltips=rows, formatters=fmts))
    return r, src


def add_channel(p, scene, name, *, palette="greys", low=None, high=None, alpha=1.0, colorbar=True):
    """Draws a calibrated channel with a colour mapper (IR: cold = white), NaN transparent."""
    prod = scene[name]
    vals = prod.data[np.isfinite(prod.data)]
    lo, hi = (np.percentile(vals, [1, 99]) if vals.size else (0.0, 1.0))
    pal = PALETTES.get(palette, palette)
    if palette == "greys" and prod.units and prod.units.startswith("brightness"):
        pal = pal[::-1]  # satellite convention: cold cloud tops bright
    mapper = LinearColorMapper(
        palette=pal, low=lo if low is None else low, high=hi if high is None else high, nan_color=(0, 0, 0, 0)
    )
    src = image_source(scene, name)
    r = p.image(image="image", x="x", y="y", dw="dw", dh="dh", source=src, color_mapper=mapper, global_alpha=alpha)
    rows, fmts = lonlat_tooltips(scene.grid)
    rows.append((name, f"@image{channel_format(prod.units)}"))
    p.add_tools(HoverTool(renderers=[r], tooltips=rows, formatters=fmts))
    if colorbar:
        p.add_layout(ColorBar(color_mapper=mapper, title=prod.units, width=12), "right")
    return r, src, mapper

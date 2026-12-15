"""Interactive fcirgb dashboard (Bokeh server): switch composites, slots, regions and overlays live.

    bokeh serve --show bokeh_dashboard.py --args /path/to/archive

Then open http://localhost:5006/bokeh_dashboard. What it does:

* Composite / channel picker (all recipes and the 16 channels), night blend, --sunz.
* Time slider + play over every slot found in the archive.
* Region presets, plus "Render this view": zoom in, click, and the area on screen is
  re-rendered at exactly the screen's pixel size (or tick "Follow zoom" to do it automatically).
* Overlays drawn by fcirgb (coastlines, borders, grid, label), basemap choice, opacity.
* Hover: lon/lat plus the input channels of the composite (K or %) under the mouse.
* Channels get a colour bar and a palette choice.

Rendering runs in a background thread (fcirgb releases the GIL), so the page stays responsive.
Results are cached, so going back to a slot or composite is instant.
"""

import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

from bokeh.core.property.descriptors import UnsetValueError
from bokeh.events import RangesUpdate
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (
    Button, CheckboxGroup, ColorBar, ColumnDataSource, Div, HoverTool, LinearColorMapper,
    RadioButtonGroup, Select, Slider, TileRenderer, WMTSTileSource,
)
from bokeh.palettes import Greys256
import numpy as np

import fcirgb
from fcirgb_bokeh import PALETTES, channel_format, channel_to_bokeh, lonlat_tooltips, map_figure, rgba_to_bokeh

ARCHIVE = sys.argv[1] if len(sys.argv) > 1 else "."
SLOTS = fcirgb.find_slots(ARCHIVE)
RECIPES = {r.name: r for r in fcirgb.recipes()}
NIGHT = ["(none)"] + [r.name for r in RECIPES.values() if not r.daytime]
REGIONS = {
    "Europe": (-25, 30, 45, 65),
    "Mediterranean": (-10, 29, 37, 47),
    "Sahara": (-18, 12, 35, 35),
    "Africa": (-20, -36, 52, 38),
    "South Atlantic": (-55, -45, 5, 0),
    "Arabia": (30, 10, 62, 35),
    "Full disk": (-80, -78, 80, 78),
}
BASEMAPS = {
    "Esri grey": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{Z}/{Y}/{X}",
    "Esri imagery": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{Z}/{Y}/{X}",
    "OpenStreetMap": "https://tile.openstreetmap.org/{Z}/{X}/{Y}.png",
    "(none)": None,
}
OVERLAYS = ["coastlines", "borders", "lat/lon grid", "label", "sunz (VIS/NIR)"]
MAX_PIXELS = 12_000_000  # keep the browser happy
R = 6378137.0

doc = curdoc()
executor = ThreadPoolExecutor(max_workers=1)
state = {"token": 0, "bbox": REGIONS["Europe"], "playing": None, "follow_cb": None}


# ---------------------------------------------------------------------------- rendering
@lru_cache(maxsize=24)
def cached_render(what, slot_idx, bbox, res, resample, night, overlays):
    """fcirgb call, cached on all parameters (tuples only)."""
    ov = set(overlays)
    return fcirgb.render(
        list(what), SLOTS[slot_idx].files, bbox=bbox, res=res, resample=resample,
        night=night, sunz="sunz (VIS/NIR)" in ov,
        coastlines=(255, 255, 0, 200) if "coastlines" in ov else False,
        borders=(255, 255, 255, 150) if "borders" in ov else False,
        grid=10 if "lat/lon grid" in ov else False,
        label=True if "label" in ov else False, label_color="white",
        max_pixels=MAX_PIXELS,
    )


def merc_bbox_to_lonlat(x0, x1, y0, y1):
    lon = lambda x: max(-180.0, min(180.0, math.degrees(x / R)))  # noqa: E731
    lat = lambda y: max(-85.0, min(85.0, math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)))  # noqa: E731
    return (lon(x0), lat(y0), lon(x1), lat(y1))


def auto_res(bbox):
    """km per pixel so the image has about the plot's pixel width (fcirgb km = equator metres)."""
    try:
        width_px = max(p.inner_width or 900, 300)  # known once the browser has laid the plot out
    except UnsetValueError:
        width_px = 900
    km = (math.radians(bbox[2] - bbox[0]) * R / 1000.0) / width_px
    return max(0.5, round(km, 2))


def products():
    """(fcirgb `what` tuple, product name shown, hover channels)."""
    name = what.value
    if name in fcirgb.CHANNELS:
        return (name,), name, []
    chans = list(RECIPES[name].channels)
    shown = name
    if RECIPES[name].daytime and night.value != "(none)":
        shown = f"{name}+{night.value}"
        chans += [c for c in RECIPES[night.value].channels if c not in chans]
    return tuple([name, *chans]), shown, chans


def request(*_):
    """Collect the widget state and render in the background (latest request wins)."""
    state["token"] += 1
    token = state["token"]
    what_t, shown, chans = products()
    bbox = state["bbox"]
    res = auto_res(bbox) if res_pick.value == "auto" else float(res_pick.value)
    params = (what_t, int(slot.value), tuple(round(v, 4) for v in bbox), res,
              ["nearest", "bilinear"][resample.active],
              night.value if night.value != "(none)" and shown != what_t[0] else None,
              tuple(OVERLAYS[i] for i in overlays.active))
    status.text = f"⏳ rendering <b>{shown}</b> {SLOTS[int(slot.value)].timestamp} at {res:g} km …"

    def work():
        t = time.perf_counter()
        try:
            scene, err = cached_render(*params), None
        except Exception as e:  # FcirgbError: show it, keep the old image
            scene, err = None, e
        doc.add_next_tick_callback(partial(show, token, scene, err, shown, chans, time.perf_counter() - t))

    executor.submit(work)


def show(token, scene, err, shown, chans, secs):
    if token != state["token"]:
        return  # a newer request is on its way
    if err is not None:
        status.text = f"<span style='color:#c00'>⚠ {err}</span>"
        return
    g, prod = scene.grid, scene[shown]
    x0, y0, x1, y1 = g.extent
    base = {"x": [x0], "y": [y0], "dw": [x1 - x0], "dh": [y1 - y0]}
    if prod.is_rgb:
        rgb_src.data = {**base, "image": [rgba_to_bokeh(prod.data)],
                        **{c: [channel_to_bokeh(scene[c].data)] for c in chans}}
        rgb_hover.tooltips = lonlat_tooltips(g)[0] + [(c, f"@{c}{channel_format(scene[c].units)}") for c in chans]
        empty = {"x": [], "y": [], "dw": [], "dh": [], "image": []}
        ch_src.data = empty
    else:
        vals = prod.data[np.isfinite(prod.data)]
        lo, hi = np.percentile(vals, [1, 99]) if vals.size else (0, 1)
        pal = PALETTES[palette.value]
        if palette.value == "greys" and prod.units.startswith("brightness"):
            pal = pal[::-1]  # cold cloud tops white
        mapper.update(palette=pal, low=float(lo), high=float(hi))
        colorbar.title = prod.units
        ch_src.data = {**base, "image": [channel_to_bokeh(prod.data)]}
        ch_hover.tooltips = lonlat_tooltips(g)[0] + [(shown, f"@image{channel_format(prod.units)}")]
        rgb_src.data = {"x": [], "y": [], "dw": [], "dh": [], "image": []}
    colorbar.visible = not prod.is_rgb
    p.title.text = f"{shown}   {scene.timestamp}   ({g.width}×{g.height} px)"
    st = scene.stats
    status.text = (f"✓ {shown} · {scene.timestamp} · {g.width}×{g.height} px · {secs:.2f} s"
                   f"<br><small>{st['chunks'] - st['skipped']} of {st['chunks']} chunks read"
                   f"{' · HRFI: ' + ','.join(st['hrfi']) if st['hrfi'] else ''}"
                   f"{' · (cached)' if secs < 0.01 else ''}</small>")


# ---------------------------------------------------------------------------- figure
first = fcirgb.render("ir_105", SLOTS[0].files, bbox=REGIONS["Europe"], res=50)  # tiny: just the grid
p = map_figure(first.grid, title="fcirgb", tiles=None, min_border_left=60)
tiles = TileRenderer(tile_source=WMTSTileSource(url=BASEMAPS["Esri grey"], attribution="Tiles © Esri"))
p.renderers.append(tiles)

rgb_src = ColumnDataSource({"x": [], "y": [], "dw": [], "dh": [], "image": []})
ch_src = ColumnDataSource({"x": [], "y": [], "dw": [], "dh": [], "image": []})
mapper = LinearColorMapper(palette=Greys256[::-1], low=200, high=300, nan_color=(0, 0, 0, 0))
rgb_r = p.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=rgb_src)
ch_r = p.image(image="image", x="x", y="y", dw="dw", dh="dh", source=ch_src, color_mapper=mapper)
rows, fmts = lonlat_tooltips(first.grid)
rgb_hover = HoverTool(renderers=[rgb_r], tooltips=rows, formatters=fmts)
ch_hover = HoverTool(renderers=[ch_r], tooltips=rows, formatters=dict(fmts))
p.add_tools(rgb_hover, ch_hover)
colorbar = ColorBar(color_mapper=mapper, width=12, visible=False)
p.add_layout(colorbar, "right")


# ---------------------------------------------------------------------------- widgets
what = Select(title="Composite / channel", value="dust",
              options={"Composites": list(RECIPES), "Channels": list(fcirgb.CHANNELS)})
night = Select(title="Night side (daytime composites)", value="(none)", options=NIGHT)
slot = Slider(title="Slot", start=0, end=max(len(SLOTS) - 1, 1), value=0, step=1, show_value=False,
              disabled=len(SLOTS) < 2)
slot_label = Div(text=f"<b>{SLOTS[0].timestamp}</b>  ({len(SLOTS)} slot{'s' if len(SLOTS) > 1 else ''})")
play = Button(label="► Play", disabled=len(SLOTS) < 2)
region = Select(title="Region", value="Europe", options=list(REGIONS))
view_btn = Button(label="🔍 Render this view", button_type="primary")
follow = CheckboxGroup(labels=["Follow zoom (re-render after pan/zoom)"], active=[])
res_pick = Select(title="Pixel size, km", value="auto", options=["auto", "1", "2", "3", "4", "6", "8", "12", "20"])
resample = RadioButtonGroup(labels=["nearest", "bilinear"], active=0)
overlays = CheckboxGroup(labels=OVERLAYS, active=[0])
basemap = Select(title="Basemap", value="Esri grey", options=list(BASEMAPS))
opacity = Slider(title="Opacity", start=0, end=1, value=1, step=0.05)
palette = Select(title="Palette (channels)", value="greys", options=list(PALETTES))
status = Div(text="", width=280)


def on_region(_a, _o, name):
    state["bbox"] = REGIONS[name]
    w, s, e, n = REGIONS[name]
    x0, x1 = math.radians(w) * R, math.radians(e) * R
    y0, y1 = (R * math.log(math.tan(math.pi / 4 + math.radians(v) / 2)) for v in (s, n))
    p.x_range.update(start=x0, end=x1)
    p.y_range.update(start=y0, end=y1)
    request()


def on_view(*_):
    state["bbox"] = merc_bbox_to_lonlat(p.x_range.start, p.x_range.end, p.y_range.start, p.y_range.end)
    request()


def on_ranges(_event):
    if not follow.active:
        return
    if state["follow_cb"] is not None:  # debounce: render 400 ms after the last change
        try:
            doc.remove_timeout_callback(state["follow_cb"])
        except ValueError:
            pass
    state["follow_cb"] = doc.add_timeout_callback(on_view, 400)


def on_slot(_a, _o, v):
    slot_label.text = f"<b>{SLOTS[int(v)].timestamp}</b>  ({len(SLOTS)} slots)"
    request()


def on_play():
    if state["playing"]:
        doc.remove_periodic_callback(state["playing"])
        state["playing"] = None
        play.label = "► Play"
    else:
        state["playing"] = doc.add_periodic_callback(lambda: setattr(slot, "value", (slot.value + 1) % len(SLOTS)), 1200)
        play.label = "❚❚ Pause"


def on_basemap(_a, _o, name):
    url = BASEMAPS[name]
    tiles.visible = url is not None
    if url:
        tiles.tile_source = WMTSTileSource(url=url, attribution="© Esri" if "arcgis" in url else "© OpenStreetMap contributors")


def on_what(_a, _o, name):
    night.disabled = not (name in RECIPES and RECIPES[name].daytime)
    palette.disabled = name not in fcirgb.CHANNELS
    request()


what.on_change("value", on_what)
for w in (night, res_pick, palette):
    w.on_change("value", lambda a, o, n: request())
resample.on_change("active", lambda a, o, n: request())
overlays.on_change("active", lambda a, o, n: request())
slot.on_change("value", on_slot)
region.on_change("value", on_region)
view_btn.on_click(on_view)
play.on_click(on_play)
basemap.on_change("value", on_basemap)
p.on_event(RangesUpdate, on_ranges)
opacity.js_link("value", rgb_r.glyph, "global_alpha")
opacity.js_link("value", ch_r.glyph, "global_alpha")
night.disabled, palette.disabled = True, True

controls = column(
    Div(text="<h3 style='margin:0'>fcirgb dashboard</h3>"), status, what, night, slot, slot_label, play,
    region, view_btn, follow, res_pick, Div(text="Resampling"), resample,
    Div(text="Overlays (drawn by fcirgb)"), overlays, basemap, opacity, palette,
    width=300, sizing_mode="stretch_height", styles={"overflow-y": "auto"},
)
doc.add_root(row(controls, p, sizing_mode="stretch_both"))
doc.title = "fcirgb dashboard"
doc.add_next_tick_callback(lambda: on_region(None, None, "Europe"))

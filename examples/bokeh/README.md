# Plotting fcirgb results with Bokeh

`fcirgb.render()` returns plain NumPy arrays plus their georeferencing, which is all Bokeh needs.
The default Web-Mercator output is EPSG:3857 in metres, the CRS of Bokeh's map tiles, so the
images sit on a real basemap without any conversion.

```bash
pip install bokeh            # plus the fcirgb Python module (see docs/PYTHON.md)
cd examples/bokeh
```

| File | What it is |
|---|---|
| `fcirgb_bokeh.py` | small helpers used by the three scripts (import them in your own code too) |
| `bokeh_plots.py` | five static plots, each a standalone HTML file |
| `bokeh_switcher.py` | one standalone HTML file that switches composites and slots in the browser (no server) |
| `bokeh_dashboard.py` | a live dashboard (Bokeh server): any composite or channel, any slot, any area |

## 1. The two things to know

**RGBA composites → `image_rgba`.** Bokeh wants one `uint32` per pixel and draws row 0 at the
bottom, while fcirgb's row 0 is north:

```python
def rgba_to_bokeh(rgba):                       # (H, W, 4) uint8 -> (H, W) uint32, flipped
    return np.ascontiguousarray(rgba[::-1]).view(np.uint32).reshape(rgba.shape[:2])
```

**Placement = the grid extent.** `x, y` = lower-left corner and `dw, dh` = size, in CRS units:

```python
x0, y0, x1, y1 = scene.grid.extent
p.image_rgba(image=[rgba_to_bokeh(scene["dust"].data)], x=x0, y=y0, dw=x1 - x0, dh=y1 - y0)
```

## 2. Minimal example

```python
import numpy as np
import fcirgb
from bokeh.plotting import figure, show

scene = fcirgb.render("dust", "path/to/slot", bbox=(-25, 25, 45, 65), res=6)
x0, y0, x1, y1 = scene.grid.extent

p = figure(x_range=(x0, x1), y_range=(y0, y1), x_axis_type="mercator", y_axis_type="mercator",
           match_aspect=True, sizing_mode="stretch_both", title=f"Dust {scene.timestamp}")
p.add_tile("Esri.WorldGrayCanvas")                     # basemap (no API key needed)
rgba = np.ascontiguousarray(scene["dust"].data[::-1]).view(np.uint32)[..., 0]
p.image_rgba(image=[rgba], x=x0, y=y0, dw=x1 - x0, dh=y1 - y0, global_alpha=0.9)
show(p)
```

A channel, with a colour bar (NaN stays transparent):

```python
from bokeh.models import ColorBar, LinearColorMapper
from bokeh.palettes import Greys256

scene = fcirgb.render("ir_105", "path/to/slot", bbox=(-25, 25, 45, 65), res=6)
bt = scene["ir_105"].data[::-1]                                   # flip rows
mapper = LinearColorMapper(palette=Greys256[::-1], low=200, high=300, nan_color=(0, 0, 0, 0))
p.image(image=[bt], x=x0, y=y0, dw=x1 - x0, dh=y1 - y0, color_mapper=mapper)
p.add_layout(ColorBar(color_mapper=mapper, title="K"), "right")
```

In Jupyter: `from bokeh.io import output_notebook; output_notebook()`, then `show(p)` draws in the cell.

## 3. Hover with the real channel values

Extra 2-D columns in an image's `ColumnDataSource` are read at the pixel under the mouse. Put the
composite's input channels next to it and the tooltip shows brightness temperatures behind the colours:

```python
scene = fcirgb.render("dust,ir_123,ir_105,ir_87", slot, bbox=bbox, res=6)   # one read for all
src = ColumnDataSource({"image": [rgba_to_bokeh(scene["dust"].data)],
                        **{c: [scene[c].data[::-1]] for c in ("ir_123", "ir_105", "ir_87")},
                        "x": [x0], "y": [y0], "dw": [x1 - x0], "dh": [y1 - y0]})
r = p.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=src)
p.add_tools(HoverTool(renderers=[r], tooltips=[("IR12.3", "@ir_123{0.1} K"), ("IR10.5", "@ir_105{0.1} K"),
                                               ("IR8.7", "@ir_87{0.1} K")]))
```

`fcirgb_bokeh.add_rgb()` does this for any recipe, and adds lon/lat (computed in the browser) to the
tooltip, also for the native geostationary view.

## 4. Static plots: `bokeh_plots.py`

```bash
python bokeh_plots.py /path/to/slot -o bokeh_out
```

1. dust over a basemap, hover = lon/lat + IR12.3 / IR10.5 / IR8.7
2. IR10.5 with a colour bar (cold = white; `palette="turbo"` / `"inferno"` work too)
3. dust and airmass side by side with linked pan/zoom
4. natural colour blended into night microphysics, coastlines and borders drawn by fcirgb
5. the native geostationary view (`proj="geos"`), hover in lon/lat

## 5. One HTML file, switch composites: `bokeh_switcher.py`

```bash
python bokeh_switcher.py /path/to/archive -c dust,airmass,ash,natural_color --bbox=-25,25,45,65 --res 8
```

Renders every (slot × composite) once and embeds them all. In the browser: a composite drop-down,
a time slider with Play, and an opacity slider over the basemap. Switching is instant (CustomJS),
and the file works offline and on any static web host.

The file grows with slots × composites × pixels. 4 composites × 6 slots at 8 km over Europe is
about 25 MB. Use a coarser `--res` or a smaller `--bbox`, or the dashboard below.

## 6. Live dashboard: `bokeh_dashboard.py`

```bash
bokeh serve --show bokeh_dashboard.py --args /path/to/archive
```

Opens http://localhost:5006/bokeh_dashboard:

- **Composite / channel** picker (all 14 recipes and 16 channels); **Night side** blend for daytime composites
- **Slot** slider and **Play** through all slots in the archive
- **Region** presets; **Render this view**: zoom in, click, and exactly the visible area is re-rendered at
  the screen's pixel size, so you can zoom down to native resolution. **Follow zoom** does it automatically.
- Pixel size (auto or fixed km), nearest/bilinear, overlays drawn by fcirgb (coastlines, borders,
  grid, label), `--sunz`
- Basemap (Esri grey / Esri imagery / OpenStreetMap / none) and opacity
- Hover: lon/lat + the composite's input channels; colour bar and palette for channels
- The status line shows the slot, size, render time and how many chunks were read

Rendering runs in a background thread (fcirgb releases the GIL), so the page stays responsive.
The last 24 results are cached, so stepping back through slots is instant. Errors (an area too
large, a missing channel) appear in the status line.

To let others on your network use it:
`bokeh serve bokeh_dashboard.py --address 0.0.0.0 --allow-websocket-origin=YOURHOST:5006 --args /data/archive`

## 7. Tips

- **Size**: a browser handles a few million pixels well. Choose `res` / `bbox` for that, e.g. 8–12 km
  for the full disk and 1–3 km for a region. The dashboard's `auto` pixel size does this for you.
- **Offline HTML**: by default the HTML loads BokehJS from cdn.bokeh.org. Set `BOKEH_RESOURCES=inline`
  to put it inside the file (about +1 MB).
- **Basemap tiles** come from the internet. CartoDB tiles now require an API key, so the
  examples use Esri; any `xyzservices` name works with `p.add_tile(...)`.
- **Overlays** (`coastlines=...`) are drawn into composites only, never into channel data.
  Over a channel, use the basemap, or draw lines with Bokeh (`p.multi_line`).
- `proj="latlon"` plots work the same way (axes in degrees, no tiles). `proj="geos"` gives the
  satellite's view in metres. `fcirgb_bokeh.map_figure()` handles all three.

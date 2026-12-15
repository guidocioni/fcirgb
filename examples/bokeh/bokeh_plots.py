"""Static Bokeh plots of fcirgb results, written as standalone HTML files.

    python bokeh_plots.py /path/to/slot [-o bokeh_out]

1. dust over a map, hover = lon/lat + the three IR channels behind the colours
2. IR10.5 brightness temperature with a colour bar and hover values
3. dust and airmass side by side, pan/zoom linked
4. natural colour (day) blended into night microphysics, with coastlines and borders
5. the native geostationary view (no reprojection)

The images are embedded in the HTML, so keep them moderate (a few million pixels):
use `res` / `bbox` for that.
"""

import argparse
from pathlib import Path

from bokeh.io import output_file, save
from bokeh.layouts import gridplot

import fcirgb
from fcirgb_bokeh import add_channel, add_rgb, map_figure

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("slot", help="folder (or .nc files) of ONE slot")
ap.add_argument("-o", "--out", default="bokeh_out")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True)

EUROPE = (-25, 25, 45, 65)

# One render call: the channels are read once and shared by all products.
scene = fcirgb.render("dust,airmass,ir_123,ir_105,ir_87", args.slot, bbox=EUROPE, res=6)
print(scene.timestamp, scene.grid.shape, scene.grid.crs)

# ---- 1. composite over a basemap, with hover --------------------------------
p = map_figure(scene.grid, title=f"Dust RGB  {scene.timestamp}")
add_rgb(p, scene, "dust", alpha=0.9)
output_file(out / "1_dust.html", title="fcirgb dust")
save(p)

# ---- 2. a calibrated channel with colour bar ---------------------------------
p = map_figure(scene.grid, title=f"IR10.5 brightness temperature  {scene.timestamp}")
add_channel(p, scene, "ir_105", palette="greys")  # cold = white; try "turbo" or "inferno"
output_file(out / "2_ir105.html", title="fcirgb ir_105")
save(p)

# ---- 3. two composites, linked pan / zoom -------------------------------------
a = map_figure(scene.grid, title="dust", sizing_mode="scale_width")
add_rgb(a, scene, "dust")
b = map_figure(scene.grid, title="airmass", x_range=a.x_range, y_range=a.y_range, sizing_mode="scale_width")
add_rgb(b, scene, "airmass")
output_file(out / "3_linked.html", title="fcirgb linked views")
save(gridplot([[a, b]], sizing_mode="scale_width"))

# ---- 4. day/night blend with overlays drawn by fcirgb -------------------------
day = fcirgb.render(
    "natural_color", args.slot, bbox=EUROPE, res=6, sunz=True, night="night_microphysics",
    coastlines=(255, 255, 0, 200), borders=(255, 255, 255, 140),
)
name = "natural_color+night_microphysics"
p = map_figure(day.grid, title=f"{name}  {day.timestamp}", tiles=None, background_fill_color="black")
add_rgb(p, day, name)
output_file(out / "4_day_night.html", title="fcirgb day/night")
save(p)

# ---- 5. native satellite view --------------------------------------------------
disk = fcirgb.render("airmass", args.slot, proj="geos", res=12, coastlines="black")
p = map_figure(disk.grid, title="airmass, geostationary view", background_fill_color="#202020")
add_rgb(p, disk, "airmass")
output_file(out / "5_geos.html", title="fcirgb geos")
save(p)

print("wrote", *sorted(str(f) for f in out.glob("*.html")), sep="\n  ")

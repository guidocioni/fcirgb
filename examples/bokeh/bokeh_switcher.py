"""One standalone HTML file that switches between composites and slots, without a server.

    python bokeh_switcher.py /path/to/archive -c dust,airmass,ash,natural_color --bbox=-25,25,45,65 --res 8

Every (slot, composite) image is rendered up front and embedded in the page, so the file can be
mailed or put on any web server; switching happens in the browser (CustomJS). The file size
grows with slots x composites x pixels: keep `--res` coarse or the `--bbox` small. For big
areas or many slots use the live dashboard (bokeh_dashboard.py) instead.
"""

import argparse

from bokeh.io import output_file, save
from bokeh.layouts import column, row
from bokeh.models import Button, ColumnDataSource, CustomJS, Div, HoverTool, Select, Slider

import fcirgb
from fcirgb_bokeh import lonlat_tooltips, map_figure, placement, rgba_to_bokeh

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("archive", help="folder with one or more slots")
ap.add_argument("-c", "--composites", default="dust,airmass,ash,night_microphysics")
ap.add_argument("--bbox", default="-25,25,45,65", help="W,S,E,N degrees")
ap.add_argument("--res", default="8", help="km (default 8)")
ap.add_argument("--sunz", action="store_true", help="solar-zenith correction for daytime composites")
ap.add_argument("-o", "--out", default="fcirgb_switcher.html")
args = ap.parse_args()

names = [c.strip() for c in args.composites.split(",") if c.strip()]
bbox = tuple(float(v) for v in args.bbox.split(","))
slots = fcirgb.find_slots(args.archive)

# All images, keyed "composite|slot index", in one data source (sent as compact binary).
store, times, grid = {}, [], None
for k, slot in enumerate(slots):
    scene = fcirgb.render(names, slot.files, bbox=bbox, res=args.res, sunz=args.sunz,
                          coastlines=(255, 255, 0, 180), borders=(255, 255, 255, 120))
    grid = grid or scene.grid
    times.append(f"{slot.start[:4]}-{slot.start[4:6]}-{slot.start[6:8]} {slot.start[8:10]}:{slot.start[10:12]} UTC"
                 if slot.start else slot.key)
    for n in names:
        store[f"{n}|{k}"] = [rgba_to_bokeh(scene[n].data)]
    print(f"rendered {slot.timestamp}")
store_src = ColumnDataSource(store)

src = ColumnDataSource({**placement(grid), "image": store[f"{names[0]}|0"]})
p = map_figure(grid, title=f"{names[0]}  {times[0]}")
img = p.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=src)
rows, fmts = lonlat_tooltips(grid)
p.add_tools(HoverTool(renderers=[img], tooltips=rows, formatters=fmts))

pick = Select(title="Composite", value=names[0], options=names, width=220)
time = Slider(title="Slot", start=0, end=max(len(slots) - 1, 1), value=0, step=1, width=220,
              disabled=len(slots) < 2, show_value=False)
when = Div(text=f"<b>{times[0]}</b>")
alpha = Slider(title="Opacity over the basemap", start=0, end=1, value=1, step=0.05, width=220)
play = Button(label="► Play", width=220, disabled=len(slots) < 2)

swap = CustomJS(args=dict(src=src, store=store_src, pick=pick, time=time, when=when, title=p.title, times=times),
                code="""
    const key = pick.value + "|" + time.value;
    src.data = {...src.data, image: store.data[key]};
    when.text = "<b>" + times[time.value] + "</b>";
    title.text = pick.value + "  " + times[time.value];
""")
pick.js_on_change("value", swap)
time.js_on_change("value", swap)
alpha.js_link("value", img.glyph, "global_alpha")
play.js_on_click(CustomJS(args=dict(time=time, play=play), code="""
    if (window._fcirgb_timer) {
        clearInterval(window._fcirgb_timer); window._fcirgb_timer = null; play.label = "► Play";
    } else {
        window._fcirgb_timer = setInterval(() => { time.value = (time.value + 1) % (time.end + 1); }, 700);
        play.label = "❚❚ Pause";
    }
"""))

output_file(args.out, title="fcirgb composites")
save(row(column(pick, time, when, play, alpha, width=240), p, sizing_mode="stretch_both"))
print("wrote", args.out)

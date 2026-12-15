# Overlay data

Coastlines and land borders from [Natural Earth](https://www.naturalearthdata.com) (public domain),
1:50m and 1:10m scale, converted with `tools/make_overlay_data.py` and embedded in the binary.

Regenerate (e.g. after a Natural Earth update):

```bash
B=https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson
for s in 50m 10m; do
  curl -LO $B/ne_${s}_coastline.geojson
  curl -LO $B/ne_${s}_admin_0_boundary_lines_land.geojson
  python tools/make_overlay_data.py ne_${s}_coastline.geojson data/coastlines_${s}.bin
  python tools/make_overlay_data.py ne_${s}_admin_0_boundary_lines_land.geojson data/borders_${s}.bin
done
```

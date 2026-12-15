#!/usr/bin/env python3
"""Convert GeoJSON lines/polygons (e.g. Natural Earth) to fcirgb's compact overlay format.

    python tools/make_overlay_data.py ne_50m_coastline.geojson data/coastlines_50m.bin

Format: b"FCOV" | u32 LE uncompressed size | zlib( u32 nlines, then per line: varint npts,
zigzag-varint lon/lat of the first point and of each following delta, in 1e-5 degree ).
Natural Earth data are public domain (https://www.naturalearthdata.com).
"""
import json
import struct
import sys
import zlib


def lines_of(geom):
    t, c = geom["type"], geom["coordinates"]
    if t == "LineString":
        yield c
    elif t == "MultiLineString":
        yield from c
    elif t == "Polygon":
        yield from c
    elif t == "MultiPolygon":
        for poly in c:
            yield from poly


def varint(n, out):
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return


def zz(v):
    return (v << 1) ^ (v >> 63)


def main(src, dst):
    feats = json.load(open(src, encoding="utf-8"))["features"]
    lines = [ln for f in feats if f.get("geometry") for ln in lines_of(f["geometry"]) if len(ln) >= 2]
    body = bytearray(struct.pack("<I", len(lines)))
    npts = 0
    for ln in lines:
        varint(len(ln), body)
        px = py = 0
        for lon, lat, *_ in ln:
            x, y = round(lon * 1e5), round(lat * 1e5)
            varint(zz(x - px), body)
            varint(zz(y - py), body)
            px, py = x, y
        npts += len(ln)
    blob = b"FCOV" + struct.pack("<I", len(body)) + zlib.compress(bytes(body), 9)
    open(dst, "wb").write(blob)
    print(f"{dst}: {len(lines)} lines, {npts} points, {len(blob)} bytes")


if __name__ == "__main__":
    main(*sys.argv[1:3])

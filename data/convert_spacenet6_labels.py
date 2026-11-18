"""Rasterise the SpaceNet 6 building footprints onto the converted 128 x 128 patches (binary building / background).

data/convert_spacenet6.py cut every 900 x 900 tile (0.5 m) into non-overlapping 512 x 512 windows and resized them to
128 x 128 (2 m). Here the building polygons of the same tile (UTM coordinates, EPSG:32631) are mapped to pixel
coordinates with the GeoTIFF's ModelTiepoint / ModelPixelScale tags, drawn at the native 0.5 m resolution, cut with the
same window and area-averaged down to 128 x 128; a pixel is "building" when more than half of it is covered. Both
sensors share the grid (checked in the zero-shot work: no flip needed), so one mask serves optical and SAR.

Writes <out>/masks/<patch>.pt (int64, 0 background / 1 building) and <out>/labels.json (coverage statistics).

    python data/convert_spacenet6_labels.py --geojson data/spacenet6/train/train/AOI_11_Rotterdam/geojson_buildings \
        --tiles data/spacenet6/train/train/AOI_11_Rotterdam/PS-RGB --out data/spacenet6_dataset
"""
import argparse
import glob
import json
import os
import struct

import numpy as np
import torch
from PIL import Image, ImageDraw

_TYPE_FMT = {1: ("B", 1), 3: ("H", 2), 4: ("I", 4), 8: ("h", 2), 9: ("i", 4), 11: ("f", 4), 12: ("d", 8)}


def read_geo(path):
    """(origin_x, origin_y, pixel_size_x, pixel_size_y) of a north-up GeoTIFF, from its ModelTiepoint / ModelPixelScale tags."""
    data = open(path, "rb").read()
    bo = "<" if data[:2] == b"II" else ">"
    ifd = struct.unpack(bo + "I", data[4:8])[0]
    n = struct.unpack(bo + "H", data[ifd:ifd + 2])[0]
    tags = {}
    for i in range(n):
        e = data[ifd + 2 + 12 * i: ifd + 14 + 12 * i]
        tag, typ, cnt = struct.unpack(bo + "HHI", e[:8])
        if tag not in (33550, 33922) or typ not in _TYPE_FMT:
            continue
        fmt, size = _TYPE_FMT[typ]
        off = struct.unpack(bo + "I", e[8:12])[0]
        tags[tag] = struct.unpack(bo + f"{cnt}{fmt}", data[off:off + size * cnt])
    sx, sy = tags[33550][0], tags[33550][1]
    i, j, _, x0, y0, _ = tags[33922]
    return x0 - i * sx, y0 + j * sy, sx, sy           # pixel (col,row) -> x = ox + col*sx, y = oy - row*sy


def rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [(p[0], p[1:]) for p in polys]               # (exterior ring, holes)


def tile_mask(geojson_path, geo, size=900):
    ox, oy, sx, sy = geo
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for f in json.load(open(geojson_path))["features"]:
        if not f.get("geometry"):
            continue
        for ext, holes in rings(f["geometry"]):
            draw.polygon([((x - ox) / sx, (oy - y) / sy) for x, y, *_ in ext], fill=1)
            for h in holes:
                draw.polygon([((x - ox) / sx, (oy - y) / sy) for x, y, *_ in h], fill=0)
    return np.asarray(img, dtype=np.float32)


def tile_id(path):
    return os.path.basename(path).split("_")[-1].split(".")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geojson", required=True, help="folder with the geojson_buildings files")
    ap.add_argument("--tiles", required=True, help="folder with the PS-RGB GeoTIFFs (for the geotransform)")
    ap.add_argument("--out", default="data/spacenet6_dataset")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--crop", type=int, default=512)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.out, "patches.json")))
    gj = {tile_id(p): p for p in glob.glob(os.path.join(args.geojson, "*.geojson"))}
    tif = {tile_id(p): p for p in glob.glob(os.path.join(args.tiles, "*.tif"))}
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)
    by_tile = {}
    for m in meta:
        by_tile.setdefault(m["tile"], []).append(m)
    n_missing, cover = 0, []
    for k, (t, items) in enumerate(sorted(by_tile.items(), key=lambda kv: int(kv[0]))):
        if t not in gj or t not in tif:
            n_missing += len(items)
            continue
        full = tile_mask(gj[t], read_geo(tif[t]))
        for m in items:
            win = torch.from_numpy(np.ascontiguousarray(full[m["y"]:m["y"] + args.crop, m["x"]:m["x"] + args.crop]))[None, None]
            frac = torch.nn.functional.interpolate(win, size=(args.size, args.size), mode="area")[0, 0]
            mask = (frac > 0.5).long()
            torch.save(mask, os.path.join(args.out, "masks", m["patch"]))
            cover.append(float(mask.float().mean()))
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(by_tile)} tiles", flush=True)
    stats = {"patches_labeled": len(cover), "patches_without_geojson": n_missing,
             "building_fraction_mean": float(np.mean(cover)), "building_fraction_median": float(np.median(cover)),
             "patches_with_no_building": int(sum(c == 0 for c in cover))}
    json.dump(stats, open(os.path.join(args.out, "labels.json"), "w"), indent=1)
    print("[OK]", stats)


if __name__ == "__main__":
    main()

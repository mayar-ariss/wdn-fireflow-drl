"""Fetch the fire landscape around a network: fuel models, terrain, land cover, crops, buildings and wind.

Writes, for the network's ignition box (fire-site bounding box grown by
``fire.chain.ignition_buffer_m``) grown again by ``--margin-m``, on LANDFIRE's own
30 m CONUS Albers grid (EPSG:5070), to ``data/networks/<name>/landscape/``:

    fbfm40.tif         LF2025 Scott & Burgan (2005) fire behaviour fuel models
    slope_pct.tif      LF2020 slope, percent
    aspect.tif         LF2020 aspect, degrees clockwise from north the slope faces (-1 = flat)
    worldcover.tif     ESA WorldCover 2021 v200 land cover, on the same box at 10 m
    cdl.tif            USDA NASS Cropland Data Layer, the crop on each 30 m cell (same grid)
    buildings.geojson  every building footprint, EPSG:5070 metres
    wind.csv           hourly ASOS wind at ``fire.chain.wind.station``, in its ``tz``, in
                       Kentucky's fire seasons (15 Feb-30 Apr, 1 Oct-15 Dec; KRS 149.400)
    landscape.json     the services, the grid and each file's sha256

LANDFIRE is public domain (USGS). The export is nearest-neighbour on the native
grid, so every cell is a LANDFIRE cell, not a resampled one. WorldCover (CC BY 4.0,
ESA) is warped from its 1/12000-degree grid by the modal class. The CDL (public
domain, USDA NASS) comes clipped on LANDFIRE's grid from CropScape. Buildings are
Microsoft's Global ML Building Footprints (ODbL), the tiles covering the box. Wind is
the Iowa Environmental Mesonet's archive of routine hourly METARs.

    python scripts/data/fetch_landscape.py --config data/networks/<net>/scenario_config.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # repo root first on sys.path

from scripts.common import load_config  # noqa: E402

SERVICE = "https://lfps.usgs.gov/arcgis/rest/services"
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200"
LAYERS = {
    "fbfm40": "Landfire_LF2025/LF2025_FBFM40_CONUS",
    "slope_pct": "Landfire_Topo/LF2020_SlpP_CONUS",
    "aspect": "Landfire_Topo/LF2020_Asp_CONUS",
}
BUILDINGS = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
CDL = "https://nassgeodata.gmu.edu/axis2/services/CDLService/GetCDLFile"
ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIRE_SEASONS = ((215, 430), (1001, 1215))      # month * 100 + day, inclusive (KRS 149.400)
CELL = 30.0
GRID_OFFSET = 15.0      # LANDFIRE CONUS cell edges sit at 15 m + k * 30 m in EPSG:5070
CRS_INP = "EPSG:3089"   # Kentucky Single Zone, US survey feet


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch fuels, terrain, land cover and buildings around a network.")
    ap.add_argument("--config", required=True, help="data/networks/<name>/scenario_config.yaml")
    ap.add_argument("--margin-m", type=float, default=2000.0,
                    help="beyond the ignition box, so paths to the network that leave it still burn")
    args = ap.parse_args()

    import requests
    import rasterio
    import wntr
    from pyproj import Transformer

    from wds.fire.chain import hydrant_junctions
    from wds.paths import network_name_from_inp

    cfg = load_config(args.config)
    w = cfg["fire"]["chain"]["wind"]
    station, years, tz = w["station"], w["years"], w["tz"]      # before the downloads, not after
    inp = ROOT / cfg["inp_path"]
    out = ROOT / "data" / "networks" / network_name_from_inp(inp) / "landscape"
    wn = wntr.network.WaterNetworkModel(str(inp))
    xy = np.array([wn.get_node(j).coordinates for j in hydrant_junctions(wn)], dtype=float)
    pad_ft = (float(cfg["fire"]["chain"]["ignition_buffer_m"]) + args.margin_m) / 0.3048
    lo, hi = xy.min(axis=0) - pad_ft, xy.max(axis=0) + pad_ft

    # the box's corners and edge midpoints in Albers, snapped outward to the LANDFIRE grid
    tr = Transformer.from_crs(CRS_INP, "EPSG:5070", always_xy=True)
    ex, ey = tr.transform(*np.array([[x, y] for x in np.linspace(lo[0], hi[0], 5)
                                     for y in np.linspace(lo[1], hi[1], 5)]).T)
    snap = lambda v, f: f((v - GRID_OFFSET) / CELL) * CELL + GRID_OFFSET   # noqa: E731
    bbox = [snap(min(ex), np.floor), snap(min(ey), np.floor), snap(max(ex), np.ceil), snap(max(ey), np.ceil)]
    width, height = round((bbox[2] - bbox[0]) / CELL), round((bbox[3] - bbox[1]) / CELL)

    out.mkdir(parents=True, exist_ok=True)
    meta = {"crs": "EPSG:5070", "cell_m": CELL, "bbox": bbox, "shape": [height, width],
            "margin_m": args.margin_m, "source": "LANDFIRE (USGS), public domain", "layers": {}}
    for name, layer in LAYERS.items():
        params = {"bbox": ",".join(f"{v:.0f}" for v in bbox), "bboxSR": 5070, "imageSR": 5070,
                  "size": f"{width},{height}", "format": "tiff", "pixelType": "S16", "noData": -9999,
                  "interpolation": "RSP_NearestNeighbor", "f": "image"}
        r = requests.get(f"{SERVICE}/{layer}/ImageServer/exportImage", params=params, timeout=120)
        r.raise_for_status()
        if not r.content.startswith((b"II*\x00", b"MM\x00*")):
            raise RuntimeError(f"{layer}: not a GeoTIFF: {r.content[:200]!r}")
        path = out / f"{name}.tif"
        path.write_bytes(r.content)
        with rasterio.open(path) as src:
            a = src.read(1)
            t = src.transform
            if (src.crs.to_epsg(), a.shape) != (5070, (height, width)) or \
                    not np.allclose([t.a, t.e, t.c, t.f], [CELL, -CELL, bbox[0], bbox[3]]):
                raise RuntimeError(f"{layer}: off the requested grid: {src.crs} {a.shape} {t}")
        meta["layers"][name] = {"service": f"{SERVICE}/{layer}/ImageServer",
                                "sha256": hashlib.sha256(r.content).hexdigest(),
                                "nodata_cells": int((a == -9999).sum())}
        print(f"[*] {name}: {a.shape[1]} x {a.shape[0]} cells, values {a.min()}..{a.max()}")
    meta["worldcover"] = fetch_worldcover(out, bbox)
    meta["cdl"] = fetch_cdl(out, bbox, int(cfg["fire"]["chain"]["landscape"]["cdl_year"]), requests)
    meta["buildings"] = fetch_buildings(out, bbox, requests)
    meta["wind"] = fetch_wind(out, station, years, tz, requests)
    (out / "landscape.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"OK: {out}")


def fetch_worldcover(out: Path, bbox) -> dict:
    """``worldcover.tif``: the box on a 10 m grid (three per LANDFIRE cell), each cell the
    modal WorldCover class of the 3-degree tiles over it (read in windows, not whole)."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds

    lo_lon, lo_lat, hi_lon, hi_lat = transform_bounds("EPSG:5070", "EPSG:4326", *bbox, densify_pts=21)
    tiles = [f"{WORLDCOVER}_{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}_Map.tif"
             for la in range(math.floor(lo_lat / 3) * 3, math.floor(hi_lat / 3) * 3 + 1, 3)
             for lo in range(math.floor(lo_lon / 3) * 3, math.floor(hi_lon / 3) * 3 + 1, 3)]
    dst = np.zeros((round((bbox[3] - bbox[1]) / 10), round((bbox[2] - bbox[0]) / 10)), np.uint8)
    dst_t = from_origin(bbox[0], bbox[3], 10.0, 10.0)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for k, url in enumerate(tiles):
            with rasterio.open(f"/vsicurl/{url}") as src:
                pad = 0.01      # degrees: the warp's footprint, not just the box
                win = from_bounds(lo_lon - pad, lo_lat - pad, hi_lon + pad, hi_lat + pad, src.transform)
                win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                win = win.round_offsets().round_lengths()
                reproject(src.read(1, window=win), dst, src_transform=src.window_transform(win), src_crs=src.crs,
                          dst_transform=dst_t, dst_crs="EPSG:5070", resampling=Resampling.mode,
                          src_nodata=0, dst_nodata=0, init_dest_nodata=k == 0)
    if (dst == 0).any():
        raise RuntimeError(f"worldcover: {(dst == 0).sum()} cells without a class")
    path = out / "worldcover.tif"
    with rasterio.open(path, "w", driver="GTiff", width=dst.shape[1], height=dst.shape[0], count=1, dtype="uint8",
                       crs="EPSG:5070", transform=dst_t, compress="deflate") as f:
        f.write(dst, 1)
    v, n = np.unique(dst, return_counts=True)
    print(f"[*] worldcover: {dst.shape[1]} x {dst.shape[0]} cells, classes {dict(zip(v.tolist(), n.tolist()))}")
    return {"source": "ESA WorldCover 10 m 2021 v200 (CC BY 4.0)", "tiles": tiles,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fetch_cdl(out: Path, bbox, year: int, requests) -> dict:
    """``cdl.tif``: the year's Cropland Data Layer over the box, on LANDFIRE's grid (both are
    CONUS Albers 30 m with cell edges at 15 m + k * 30 m)."""
    import re

    import rasterio

    r = requests.get(CDL, params={"year": year, "bbox": ",".join(f"{v:.0f}" for v in bbox)}, timeout=300)
    r.raise_for_status()
    url = re.search(r"<returnURL>(.*?)</returnURL>", r.text)
    if not url:
        raise RuntimeError(f"cdl: no file in the reply: {r.text[:300]!r}")
    tif = requests.get(url.group(1), timeout=300)
    tif.raise_for_status()
    path = out / "cdl.tif"
    path.write_bytes(tif.content)
    with rasterio.open(path) as src:
        a, t = src.read(1), src.transform
        if src.crs.to_epsg() != 5070 or not np.allclose([t.a, t.e, t.c, t.f], [CELL, -CELL, bbox[0], bbox[3]]) or \
                a.shape != (round((bbox[3] - bbox[1]) / CELL), round((bbox[2] - bbox[0]) / CELL)):
            raise RuntimeError(f"cdl: off the LANDFIRE grid: {src.crs} {a.shape} {t}")
    v, n = np.unique(a, return_counts=True)
    print(f"[*] cdl {year}: top classes {dict(list(zip(v[np.argsort(-n)].tolist(), np.sort(n)[::-1].tolist()))[:6])}")
    return {"source": f"USDA NASS Cropland Data Layer {year} (public domain), CropScape", "year": year,
            "sha256": hashlib.sha256(tif.content).hexdigest()}


def fetch_wind(out: Path, station: str, years, tz: str, requests) -> dict:
    """``wind.csv``: ``station``'s routine hourly reports (knots; degrees the wind blows
    from, 0 when calm) in the local time of ``tz``, kept in the fire seasons."""
    import io

    import pandas as pd

    params = {"station": station, "data": ["sknt", "drct"], "year1": years[0], "month1": 1, "day1": 1,
              "year2": years[1] + 1, "month2": 1, "day2": 1, "tz": tz, "format": "onlycomma",
              "latlon": "no", "missing": "M", "trace": "T", "direct": "no", "report_type": 3}
    r = requests.get(ASOS, params=params, timeout=900)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text), na_values="M")
    if list(d.columns) != ["station", "valid", "sknt", "drct"] or d.empty:
        raise RuntimeError(f"wind: unexpected reply: {r.text[:300]!r}")
    t = pd.to_datetime(d["valid"])
    md = t.dt.month * 100 + t.dt.day
    keep = np.logical_or.reduce([(md >= a) & (md <= b) for a, b in FIRE_SEASONS])
    d = d.loc[keep, ["valid", "sknt", "drct"]]
    path = out / "wind.csv"
    d.to_csv(path, index=False)
    print(f"[*] wind {station} {years[0]}-{years[1]}: {len(d)} hourly reports in the fire seasons, "
          f"{d.sknt.isna().mean():.1%} without speed")
    return {"source": f"ASOS {station} via Iowa Environmental Mesonet", "years": list(years), "tz": tz, "n": int(len(d)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def fetch_buildings(out: Path, bbox, requests) -> dict:
    """``buildings.geojson``: each footprint in the box from the Microsoft tiles (zoom-9
    quadkeys) over it, its ring in EPSG:5070 metres."""
    import csv
    import gzip
    import io

    from pyproj import Transformer

    to_ll = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)
    to_grid = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    lon, lat = to_ll.transform([bbox[0], bbox[0], bbox[2], bbox[2]], [bbox[1], bbox[3], bbox[1], bbox[3]])
    keys = {_quadkey(la, lo, 9) for la in np.linspace(min(lat), max(lat), 5) for lo in np.linspace(min(lon), max(lon), 5)}
    r = requests.get(BUILDINGS, timeout=120)
    r.raise_for_status()
    urls = sorted(row["Url"] for row in csv.DictReader(io.StringIO(r.text))
                  if row["QuadKey"] in keys and row["Location"] == "UnitedStates")
    if not urls:
        raise RuntimeError("buildings: no Microsoft tile covers the box")
    rings = []
    for url in urls:
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        for line in gzip.decompress(r.content).splitlines():
            ring = np.asarray(json.loads(line)["geometry"]["coordinates"][0], dtype=float)
            if min(lon) <= ring[0, 0] <= max(lon) and min(lat) <= ring[0, 1] <= max(lat):
                x, y = to_grid.transform(ring[:, 0], ring[:, 1])
                if bbox[0] <= x.mean() < bbox[2] and bbox[1] <= y.mean() < bbox[3]:
                    rings.append(np.c_[x, y])
    path = out / "buildings.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "crs": "EPSG:5070", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [r.round(2).tolist()]}}
        for r in rings]}, separators=(",", ":")) + "\n")
    print(f"[*] buildings: {len(rings)} footprints from {len(urls)} tiles")
    return {"source": "Microsoft Global ML Building Footprints (ODbL)", "tiles": urls, "n": len(rings),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _quadkey(lat: float, lon: float, zoom: int) -> str:
    s = math.sin(math.radians(lat))
    tx = int((lon + 180.0) / 360.0 * 2 ** zoom)
    ty = int((0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * 2 ** zoom)
    return "".join(str(((tx >> i) & 1) + 2 * ((ty >> i) & 1)) for i in range(zoom - 1, -1, -1))


if __name__ == "__main__":
    main()

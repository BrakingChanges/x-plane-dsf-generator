#!/usr/bin/env python3
"""
Compute the (xmin, ymin, xmax, ymax) bbox from one or more .hgt files (or a dir)
and download intersecting ESA WorldCover GeoTIFFs using streaming HTTP.

Dependencies:
    pip install geopandas shapely requests tqdm
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import List, Tuple

import geopandas as gpd
import requests
from shapely.geometry import box
from tqdm.auto import tqdm

HGT_NAME_RE = re.compile(
    r"^([NS])(\d{2})([EW])(\d{3})(?:\.[A-Za-z0-9_-]+)?\.hgt$",
    re.IGNORECASE,
)

WORLDCOVER_GRID_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v100/2020/esa_worldcover_2020_grid.geojson"
)


def collect_hgt_files(hgt_paths: List[Path], hgt_dir: Path | None) -> List[Path]:
    files = list(hgt_paths)
    if hgt_dir is not None:
        files.extend(sorted(hgt_dir.rglob("*.hgt")))
    seen = set()
    out: List[Path] = []
    for p in files:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def hgt_bbox(hgt_files: List[Path]) -> Tuple[float, float, float, float]:
    lats: List[int] = []
    lons: List[int] = []
    for p in hgt_files:
        m = HGT_NAME_RE.match(p.name)
        if not m:
            raise ValueError(f"Cannot parse lat/lon from .hgt filename: {p.name}")
        ns, lat_s, ew, lon_s = m.groups()
        lat = int(lat_s) * (1 if ns.upper() == "N" else -1)
        lon = int(lon_s) * (1 if ew.upper() == "E" else -1)
        lats.append(lat)
        lons.append(lon)
    return (float(min(lons)), float(min(lats)), float(max(lons) + 1), float(max(lats) + 1))


def download_stream(url: str, dest: Path, timeout: int = 60) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, allow_redirects=True, timeout=timeout) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total or None,
            unit="B",
            unit_scale=True,
            desc=dest.name,
            leave=False,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ESA WorldCover tiles for .hgt bounds.")
    parser.add_argument("--hgt", nargs="*", type=Path, default=[], help=".hgt files")
    parser.add_argument("--hgt-dir", type=Path, default=None, help="Directory of .hgt files")
    parser.add_argument("-o", "--output", type=Path, default=Path("worldcover"), help="Output folder")
    parser.add_argument("-y", "--year", type=int, default=2021, choices=[2020, 2021])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()

    hgt_files = collect_hgt_files(args.hgt, args.hgt_dir)
    if not hgt_files:
        print("No .hgt files found.", file=sys.stderr)
        sys.exit(1)

    xmin, ymin, xmax, ymax = hgt_bbox(hgt_files)
    print(f"HGT bbox: xmin={xmin}, ymin={ymin}, xmax={xmax}, ymax={ymax}")

    grid = gpd.read_file(WORLDCOVER_GRID_URL)
    aoi = box(xmin, ymin, xmax, ymax)
    tiles = grid[grid.intersects(aoi)]
    if tiles.empty:
        print(f"No WorldCover tiles intersect {(xmin, ymin, xmax, ymax)}")
        sys.exit(1)

    version = {2020: "v100", 2021: "v200"}[args.year]
    base = (
        f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
        f"{version}/{args.year}/map"
    )
    args.output.mkdir(parents=True, exist_ok=True)

    for tile_id in tiles["ll_tile"]:
        fname = f"ESA_WorldCover_10m_{args.year}_{version}_{tile_id}_Map.tif"
        url = f"{base}/{fname}"
        out_path = args.output / fname
        if out_path.is_file() and not args.overwrite:
            print(f"Exists, skipping: {out_path}")
            continue
        if args.dry:
            print(f"[DRY] {url} -> {out_path}")
            continue
        try:
            download_stream(url, out_path)
            print(f"Saved: {out_path}")
        except requests.HTTPError as exc:
            print(f"Failed {url}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()

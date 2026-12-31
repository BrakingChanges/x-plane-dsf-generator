#!/usr/bin/env python3
"""
End-to-end pipeline: for each HGT tile in URLS, download + extract the SRTM
tile, download the intersecting ESA WorldCover tile(s), build the DSF, then
delete the intermediates and move on.

Usage:
    python pipeline.py --token $EARTHDATA_TOKEN --dsftool /content/DSFTool \
                       --apt-dat /content/drive/MyDrive/apt.dat \
                       --osm-airports --osm-coastlines \
                       --out-dir /tmp/build_dsf

Dependencies:
    pip install numpy rasterio requests geopandas shapely tqdm
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Set, Tuple

import requests
from tqdm.auto import tqdm

# Local modules (must live next to this file).
from earthdata_downloader import download_file, extract_zip
from fetch_worldcover_for_hgt import (
    hgt_bbox,
    download_stream,
    WORLDCOVER_GRID_URL,
)
import main as builder  # the DSF builder script

import geopandas as gpd
from shapely.geometry import box


# ---------------------------------------------------------------------------
# Tile URL list
# ---------------------------------------------------------------------------

URLS = """
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S02E041.SRTMGL1.hgt/S02E041.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S02E040.SRTMGL1.hgt/S02E040.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S06E039.SRTMGL1.hgt/S06E039.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S01E041.SRTMGL1.hgt/S01E041.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S03E040.SRTMGL1.hgt/S03E040.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S03E041.SRTMGL1.hgt/S03E041.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S03E039.SRTMGL1.hgt/S03E039.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S05E038.SRTMGL1.hgt/S05E038.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S05E039.SRTMGL1.hgt/S05E039.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S04E040.SRTMGL1.hgt/S04E040.SRTMGL1.hgt.zip
https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/SRTMGL1.003/S04E039.SRTMGL1.hgt/S04E039.SRTMGL1.hgt.zip
""".strip().splitlines()


# ---------------------------------------------------------------------------
# WorldCover reference counting
# ---------------------------------------------------------------------------

def _wc_tile_ids_for_hgt(hgt_path: Path, grid) -> Set[str]:
    """Return the set of WorldCover ll_tile ids that intersect this HGT."""
    xmin, ymin, xmax, ymax = hgt_bbox([hgt_path])
    aoi = box(xmin, ymin, xmax, ymax)
    tiles = grid[grid.intersects(aoi)]
    return set(tiles["ll_tile"].tolist())


def _build_wc_refcounts(urls: List[str], grid) -> Counter:
    """
    For each URL, infer the HGT filename and count which WorldCover tile ids
    it needs.  Returns Counter: wc_tile_id -> number of SRTM tiles that need it.
    """
    counts: Counter = Counter()
    for url in urls:
        base = os.path.basename(url.split("?")[0])
        # "S02E041.SRTMGL1.hgt.zip" -> "S02E041.hgt"
        stem = base[:-4] if base.endswith(".zip") else base
        parts = stem.split(".")
        if len(parts) >= 2 and parts[-1].lower() == "hgt":
            name = parts[0] + ".hgt"
        else:
            name = stem + ".hgt"
        for tid in _wc_tile_ids_for_hgt(Path(name), grid):
            counts[tid] += 1
    return counts


# ---------------------------------------------------------------------------
# WorldCover fetch (per-tile)
# ---------------------------------------------------------------------------

def fetch_worldcover_for_hgt(
    hgt_path: Path,
    out_dir: Path,
    grid,
    year: int = 2021,
) -> List[Path]:
    """
    Ensure the WorldCover GeoTIFF(s) covering this HGT exist in out_dir.
    Downloads only what's missing.  Returns the list of paths (whether
    pre-existing or newly downloaded).
    """
    xmin, ymin, xmax, ymax = hgt_bbox([hgt_path])
    aoi = box(xmin, ymin, xmax, ymax)
    tiles = grid[grid.intersects(aoi)]
    if tiles.empty:
        return []

    version = {2020: "v100", 2021: "v200"}[year]
    base = f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/{version}/{year}/map"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: List[Path] = []
    for tile_id in tiles["ll_tile"]:
        fname = f"ESA_WorldCover_10m_{year}_{version}_{tile_id}_Map.tif"
        url = f"{base}/{fname}"
        out_path = out_dir / fname
        if not out_path.is_file():
            download_stream(url, out_path)
        paths.append(out_path)
    return paths


# ---------------------------------------------------------------------------
# Per-tile processing
# ---------------------------------------------------------------------------

def _clean_dir(d: Path, globs: Tuple[str, ...]) -> int:
    """Remove files matching any glob from d. Returns count removed."""
    n = 0
    for pat in globs:
        for p in d.glob(pat):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    return n


def process_tile(
    url: str,
    session: requests.Session,
    args,
    scratch_dir: Path,
    output_txt_dir: Path,
    hgt_out_dir: Path,
    worldcover_dir: Path,
    grid,
    wc_refcounts: Counter,
) -> bool:
    # --- 0. Clean per-tile cheap intermediates -------------------------------
    _clean_dir(scratch_dir, ("*.zip", "*.part"))
    _clean_dir(hgt_out_dir, ("*.hgt",))
    if not args.keep_txt:
        _clean_dir(output_txt_dir, ("*.txt",))

    # Do NOT clean worldcover_dir at the top — it's a shared cache.

    # --- 1. Download SRTM zip ------------------------------------------------
    filename = os.path.basename(url.split("?")[0])
    zip_path = scratch_dir / filename
    download_file(session, url, zip_path)

    # --- 2. Extract, delete zip immediately ----------------------------------
    extract_zip(zip_path, hgt_out_dir)
    try:
        zip_path.unlink()
    except OSError:
        pass

    hgt_paths = list(hgt_out_dir.glob("*.hgt"))
    if not hgt_paths:
        raise RuntimeError(f"No .hgt after extracting {filename}")
    hgt_path = hgt_paths[0]

    # --- 3. Fetch WorldCover (cached in worldcover_dir) ----------------------
    wc_paths = fetch_worldcover_for_hgt(
        hgt_path, worldcover_dir, grid=grid, year=args.worldcover_year
    )

    # --- 4. Build the DSF ----------------------------------------------------
    catalog = builder.LandcoverCatalog(dir_path=worldcover_dir)
    try:
        builder.build_single_tile(
            hgt_path=hgt_path,
            tile_override=None,
            landcover=catalog,
            base_grid=args.base_grid,
            elevation_error=args.elevation_error,
            slope_error=args.slope_error,
            out_dir=args.out_dir,
            scenery_name=args.scenery_name,
            dsftool=args.dsftool,
            apt_dat=args.apt_dat,
            osm_airports=args.osm_airports,
            airport_flatten_radius=args.airport_flatten_radius,
            extra_airports=None,
            osm_coastlines=args.osm_coastlines,
            precomputed_coastlines=None,
            refine_workers=1,
            format_workers=1,
        )
    finally:
        catalog.close()

    # --- 5. Clean cheap per-tile intermediates -------------------------------
    try:
        hgt_path.unlink()
    except OSError:
        pass

    # --- 6. Release WorldCover refcounts; delete only when zero --------------
    for wp in wc_paths:
        # Filename: ESA_WorldCover_10m_<year>_<version>_<ll_tile>_Map.tif
        #            0   1         2  3    4    5   6
        parts = wp.stem.split("_")
        ll_tile = parts[5] if len(parts) >= 6 else None
        if ll_tile is not None and ll_tile in wc_refcounts:
            wc_refcounts[ll_tile] -= 1
            if wc_refcounts[ll_tile] <= 0:
                if not args.keep_worldcover:
                    try:
                        wp.unlink()
                    except OSError:
                        pass
                del wc_refcounts[ll_tile]

    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end tile pipeline.")
    parser.add_argument("--token", default=os.environ.get("EARTHDATA_TOKEN"),
                        help="Earthdata Bearer token (or set EARTHDATA_TOKEN).")
    parser.add_argument("--dsftool", type=Path, default=None)
    parser.add_argument("--apt-dat", type=Path, default=None)
    parser.add_argument("--osm-airports", action="store_true")
    parser.add_argument("--osm-coastlines", action="store_true")
    parser.add_argument("--airport-flatten-radius", type=float, default=500.0)

    parser.add_argument("--base-grid", type=int, default=8)
    parser.add_argument("--elevation-error", type=float, default=15.0)
    parser.add_argument("--slope-error", type=float, default=8.0)
    parser.add_argument("--out-dir", type=Path, default=Path("build_dsf"))
    parser.add_argument("--scenery-name", default="zBareMesh_Batch")

    parser.add_argument("--scratch-dir", type=Path, default=Path("scratch"))
    parser.add_argument("--hgt-dir", type=Path, default=Path("extracted_hgt"))
    parser.add_argument("--worldcover-dir", type=Path, default=Path("worldcover"))
    parser.add_argument("--worldcover-year", type=int, default=2021,
                        choices=[2020, 2021],
                        help="ESA WorldCover year to use (default 2021).")
    parser.add_argument("--keep-txt", action="store_true",
                        help="Keep the intermediate .txt files.")
    parser.add_argument("--keep-worldcover", action="store_true",
                        help="Never delete WorldCover GeoTIFFs, even when their "
                             "refcount reaches zero (useful for repeat runs over "
                             "the same area).")

    args = parser.parse_args()

    if not args.token:
        print("ERROR: no token; pass --token or set EARTHDATA_TOKEN.", file=sys.stderr)
        sys.exit(1)

    # Resolve DSFTool to an absolute path once.
    if args.dsftool is not None:
        p = Path(args.dsftool)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if not p.is_file():
            print(f"ERROR: DSFTool not found: {p}", file=sys.stderr)
            sys.exit(1)
        args.dsftool = p

    for d in (args.scratch_dir, args.hgt_dir, args.worldcover_dir):
        d.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {args.token}",
        "User-Agent": "python-requests/earthdata-downloader",
        "Accept": "*/*",
    })

    # Load the WorldCover grid index once.
    grid = gpd.read_file(WORLDCOVER_GRID_URL)

    # Precompute how many SRTM tiles in this batch need each WorldCover tile.
    wc_refcounts = _build_wc_refcounts(URLS, grid)

    t0 = time.time()
    failures = []
    for url in tqdm(URLS, desc="tiles", unit="tile"):
        try:
            process_tile(
                url=url,
                session=session,
                args=args,
                scratch_dir=args.scratch_dir,
                output_txt_dir=args.out_dir / "txt",
                hgt_out_dir=args.hgt_dir,
                worldcover_dir=args.worldcover_dir,
                grid=grid,
                wc_refcounts=wc_refcounts,
            )
        except Exception as e:
            failures.append((url, str(e)))
            print(f"\n[ERROR] {url}: {e}", file=sys.stderr)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s.  {len(failures)} failure(s).")
    for url, err in failures:
        print(f"  {url}: {err}", file=sys.stderr)

    if wc_refcounts:
        print(f"\nNote: {sum(wc_refcounts.values())} WorldCover reference(s) "
              f"still pending for {len(wc_refcounts)} file(s):")
        for tid, cnt in sorted(wc_refcounts.items()):
            print(f"  {tid}: {cnt} remaining")


if __name__ == "__main__":
    main()
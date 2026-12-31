#!/usr/bin/env python3
"""
Build X-Plane 11 base-mesh DSF text files (.txt) from one or more 1x1 degree
DEM (.hgt) tiles and optional land-cover GeoTIFF(s) (e.g., ESA WorldCover),
then optionally compile them with DSFTool.

Dependencies:
    pip install numpy rasterio
    optional: pip install requests   (for --osm-airports)

Airport flattening:
    --apt-dat PATH        apt.dat (X-Plane airport data). Row 130 boundaries
                          are used to flatten terrain inside each airport.
    --osm-airports        Also query OSM Overpass for aerodromes not in apt.dat
                          (uses node/way geometry and ele tag when available).
    --airport-flatten-radius M
                          Fallback radius (metres) when only a point is known.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import os
import numpy as np

try:
    import rasterio
    from rasterio.transform import rowcol
    from rasterio.windows import from_bounds
except ImportError:
    rasterio = None

try:
    import requests
except ImportError:
    requests = None


HGT_NAME_RE = re.compile(
    r"^([NS])(\d{2})([EW])(\d{3})(?:\.[A-Za-z0-9_-]+)?\.hgt$",
    re.IGNORECASE,
)

DEFAULT_TERRAIN_DEFS: Dict[str, str] = {
    "water": "terrain_Water",
    "urban": "lib/g10/terrain10/urban_hot_dry1.ter",
    "urban_alt": "lib/g10/terrain10/urban_tmp_sdry5.ter",
    "urban_wet": "lib/g10/terrain10/urban_tmp_wet8.ter",
    "park": "lib/g10/terrain/park_tmp_sdry.ter",
    "industrial": "lib/g10/terrain/ind_wet1.ter",
    "airport": "lib/g10/terrain10/apt_tmp_dry.ter",
    "crops": "lib/g10/terrain10/crp_tmp_dry_sflat.ter",
    "crops_mosaic": "lib/g10/terrain10/crpm_wrm_wet_hill.ter",
    "orchard": "lib/g10/terrain10/orch_tmp_sdry.ter",
    "olives": "lib/g10/terrain10/olives_wrm_sdry.ter",
    "grass": "lib/g10/terrain10/sp_tmp_dry_fl.ter",
    "shrub": "lib/g10/terrain10/spr_wrm_sdry_fl.ter",
    "shrub_arid": "lib/g10/terrain10/sand_vvhot_fl_md.ter",
    "forest": "lib/g10/terrain10/broad_wrm_dry_hill.ter",
    "wetland": "lib/g10/terrain10/wetl_tmp_wet_md.ter",
    "salt_flat": "lib/g10/terrain10/salt_lake_sflat.ter",
    "sand": "lib/g10/terrain10/sand_vvhot_fl_md.ter",
    "scree": "lib/g10/terrain10/bare_scree_tmp_dry.ter",
    "rock": "lib/g10/terrain10/rock_tmp_dry_steep.ter",
    "snow": "lib/g10/terrain10/ice_cld_dry_steep.ter",
    "ice_sheet": "lib/g10/terrain10/ice_vpol_dry_flat.ter",
}


# ---------------------------------------------------------------------------
# Airport model
# ---------------------------------------------------------------------------

class Airport:
    """A single airport: name, optional boundary polygon (lon/lat), elevation."""

    def __init__(
        self,
        name: str,
        boundary: Optional[List[Tuple[float, float]]] = None,
        point: Optional[Tuple[float, float]] = None,
        elevation: Optional[float] = None,
    ) -> None:
        self.name = name
        self.boundary = boundary  # list of (lon, lat), closed implicitly
        self.point = point        # (lon, lat) fallback
        self.elevation = elevation  # metres, optional

    def bbox(self) -> Optional[Tuple[float, float, float, float]]:
        pts = self.boundary or ([self.point] if self.point else [])
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)


def parse_apt_dat(path: Path) -> List[Airport]:
    """
    Parse apt.dat and return airports whose row code 130 boundary is present.

    Row code 1:  airport header: 1 <elev_ft> <deprecated> <ICAO> <name> ...
    Row code 130: airport boundary header, followed by node rows:
        111 <lon> <lat>   (bezier node)
        112 <lon> <lat>   (bezier control)
        113 <lon> <lat>   (bezier control)
        114 <lon> <lat>   (bezier node)
        115 <lon> <lat>   (bezier control)
        116 <lon> <lat>   (bezier control)
    """
    airports: List[Airport] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    current_name = None
    current_elev_m: Optional[float] = None
    current_boundary: Optional[List[Tuple[float, float]]] = None
    in_apt = False

    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        parts = line.split()
        try:
            code = int(parts[0])
        except ValueError:
            i += 1
            continue

        if code == 1:
            # New airport. Flush previous if it had a boundary.
            if in_apt and current_boundary is not None:
                airports.append(
                    Airport(
                        name=current_name or "unknown",
                        boundary=current_boundary,
                        elevation=current_elev_m,
                    )
                )
            current_boundary = None
            current_elev_m = None
            current_name = None
            try:
                elev_ft = float(parts[1])
                current_elev_m = elev_ft * 0.3048
            except (ValueError, IndexError):
                pass
            # Name is everything after the 4th field (deprecated) and ICAO.
            if len(parts) >= 5:
                current_name = " ".join(parts[4:])
            in_apt = True

        elif code == 130 and in_apt:
            # Boundary header. Next rows (111-116) are its vertices.
            current_boundary = []
            i += 1
            while i < len(lines):
                nline = lines[i].strip()
                if not nline:
                    i += 1
                    continue
                nparts = nline.split()
                try:
                    ncode = int(nparts[0])
                except ValueError:
                    break
                if ncode in (111, 112, 113, 114, 115, 116):
                    try:
                        lon = float(nparts[1])
                        lat = float(nparts[2])
                        current_boundary.append((lon, lat))
                    except (ValueError, IndexError):
                        pass
                    i += 1
                else:
                    break
            continue

        i += 1

    if in_apt and current_boundary is not None:
        airports.append(
            Airport(
                name=current_name or "unknown",
                boundary=current_boundary,
                elevation=current_elev_m,
            )
        )
    return airports


def query_osm_airports(
    lat: int,
    lon: int,
    timeout: float = 30.0,
) -> List[Airport]:
    """
    Query Overpass for aerodromes inside the 1x1 tile. Returns Airport objects
    with either a polygon boundary (way/relation geometry) or a point.
    """
    if requests is None:
        raise RuntimeError("requests is required for --osm-airports.")
    south, west, north, east = lat, lon, lat + 1, lon + 1
    query = (
        "[out:json][timeout:25];"
        "("
        f'node["aeroway"="aerodrome"]({south},{west},{north},{east});'
        f'way["aeroway"="aerodrome"]({south},{west},{north},{east});'
        f'relation["aeroway"="aerodrome"]({south},{west},{north},{east});'
        ");"
        "out geom;"
    )
    resp = requests.post(
        "https://overpass-api.de/api/interpreter",
        data={"data": query},
        headers={"User-Agent": "XPlaneBareMeshBuilder/1.0 (helpertech83@gmail.com)"},
        timeout=timeout,
    )

    resp.raise_for_status()
    data = resp.json()
    out: List[Airport] = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        name = tags.get("name", tags.get("ref", "unnamed"))
        ele = tags.get("ele")
        elev_m = None
        if ele is not None:
            try:
                elev_m = float(str(ele).replace(",", "."))
            except ValueError:
                elev_m = None

        if el["type"] == "node":
            out.append(
                Airport(
                    name=name,
                    point=(float(el["lon"]), float(el["lat"])),
                    elevation=elev_m,
                )
            )
        elif el["type"] == "way" and el.get("geometry"):
            pts = [(float(g["lon"]), float(g["lat"])) for g in el["geometry"]]
            if len(pts) >= 3:
                out.append(
                    Airport(name=name, boundary=pts, elevation=elev_m)
                )
        elif el["type"] == "relation" and el.get("members"):
            # Combine outer ways; take the first closed ring.
            pts: List[Tuple[float, float]] = []
            for m in el["members"]:
                if m.get("role") == "outer" and m.get("geometry"):
                    for g in m["geometry"]:
                        p = (float(g["lon"]), float(g["lat"]))
                        if not pts or pts[-1] != p:
                            pts.append(p)
            if len(pts) >= 3:
                out.append(
                    Airport(name=name, boundary=pts, elevation=elev_m)
                )
    return out


def point_in_poly(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon. poly is a closed (or implicitly closed) ring."""
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi
        ):
            inside = not inside
        j = i
    return inside


def apply_airport_flattening(
    dem: np.ndarray,
    lat: int,
    lon: int,
    airports: List[Airport],
    fallback_radius_m: float = 500.0,
) -> int:
    """
    Flatten DEM inside each airport boundary to the airport elevation.
    If an airport has only a point and no elevation, the DEM sample at the
    point is used as the target. Returns number of DEM cells modified.
    """
    samples = dem.shape[0]
    intervals = samples - 1
    total = 0

    # Precompute lon/lat for every DEM row/col.
    lons = np.linspace(lon, lon + 1, samples)
    lats = np.linspace(lat, lat + 1, samples)

    for ap in airports:
        bbox = ap.bbox()
        if bbox is None:
            continue
        w, s, e, n = bbox
        # Clip to tile
        if e < lon or w > lon + 1 or n < lat or s > lat + 1:
            continue

        # Find DEM index ranges
        i0 = max(0, int(np.searchsorted(lons, w, side="left")))
        i1 = min(samples, int(np.searchsorted(lons, e, side="right")))
        j0 = max(0, int(np.searchsorted(lats, s, side="left")))
        j1 = min(samples, int(np.searchsorted(lats, n, side="right")))
        if i1 <= i0 or j1 <= j0:
            continue

        # Determine target elevation
        target = ap.elevation
        if target is None:
            if ap.point is not None:
                # Sample DEM at the point
                px = (ap.point[0] - lon) * intervals
                py = (ap.point[1] - lat) * intervals
                target = float(sample_dem(dem, px, py))
            else:
                # Use median of DEM inside bbox as a fallback
                target = float(np.median(dem[j0:j1, i0:i1]))
        if target is None:
            continue

        if ap.boundary:
            # Vectorised point-in-polygon per cell in bbox
            xs = lons[i0:i1]
            ys = lats[j0:j1]
            X, Y = np.meshgrid(xs, ys)
            mask = np.zeros_like(X, dtype=bool)
            # Ray-casting via numpy (slower but fine for small bboxes)
            n_verts = len(ap.boundary)
            j_prev = n_verts - 1
            for k in range(n_verts):
                xi, yi = ap.boundary[k]
                xj, yj = ap.boundary[j_prev]
                cond = ((yi > Y) != (yj > Y)) & (
                    X < (xj - xi) * (Y - yi) / (yj - yi + 1e-30) + xi
                )
                mask ^= cond
                j_prev = k
            if mask.any():
                dem[j0:j1, i0:i1][mask] = target
                total += int(mask.sum())
        else:
            # Point-only: flatten a small circle
            if ap.point is None:
                continue
            cx = (ap.point[0] - lon) * intervals
            cy = (ap.point[1] - lat) * intervals
            # Convert radius from metres to DEM cells
            m_per_deg_lat = 111_320.0
            m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(lat + 0.5))
            rx = fallback_radius_m / m_per_deg_lon * intervals
            ry = fallback_radius_m / m_per_deg_lat * intervals
            xs = lons[i0:i1]
            ys = lats[j0:j1]
            X, Y = np.meshgrid(xs, ys)
            px = (X - (lon + cx / intervals)) / (rx / intervals + 1e-12)
            py = (Y - (lat + cy / intervals)) / (ry / intervals + 1e-12)
            mask = (px * px + py * py) <= 1.0
            if mask.any():
                dem[j0:j1, i0:i1][mask] = target
                total += int(mask.sum())

    return total


# ---------------------------------------------------------------------------
# Existing helpers
# ---------------------------------------------------------------------------

class LandcoverCatalog:
    def __init__(self, single_path: Optional[Path] = None, dir_path: Optional[Path] = None) -> None:
        self._datasets: List[Tuple[Path, "rasterio.io.DatasetReader"]] = []
        if single_path is not None or dir_path is not None:
            if rasterio is None:
                raise RuntimeError("rasterio is required when --landcover or --landcover-dir is provided.")
        paths: List[Path] = []
        if single_path is not None:
            paths.append(single_path)
        if dir_path is not None:
            for ext in ("*.tif", "*.tiff", "*.vrt"):
                paths.extend(sorted(dir_path.rglob(ext)))
        seen = set()
        for p in paths:
            rp = p.resolve()
            if rp in seen or not p.is_file():
                continue
            seen.add(rp)
            self._datasets.append((p, rasterio.open(p)))

    def match_for_tile(self, lat: int, lon: int) -> Optional[Tuple[Path, "rasterio.io.DatasetReader"]]:
        west, south, east, north = float(lon), float(lat), float(lon + 1), float(lat + 1)
        for path, ds in self._datasets:
            b = ds.bounds
            if b.left < east and b.right > west and b.bottom < north and b.top > south:
                return path, ds
        return None

    def close(self) -> None:
        for _, ds in self._datasets:
            ds.close()
        self._datasets.clear()


def parse_tile_origin(tile: str) -> Tuple[int, int]:
    if len(tile) != 7 or tile[0] not in "+-" or tile[3] not in "+-":
        raise ValueError(f"Expected tile format like -20+057, got: {tile}")
    return int(tile[:3]), int(tile[3:])


def infer_tile_from_hgt(hgt_path: Path) -> Tuple[str, int, int]:
    match = HGT_NAME_RE.match(hgt_path.name)
    if not match:
        raise ValueError(
            f"Cannot infer tile origin from {hgt_path.name}; pass --tile for a single file."
        )
    ns, lat_s, ew, lon_s = match.groups()
    lat = int(lat_s) * (1 if ns.upper() == "N" else -1)
    lon = int(lon_s) * (1 if ew.upper() == "E" else -1)
    return f"{lat:+03d}{lon:+04d}", lat, lon


def format_dsf_bucket(lat: int, lon: int) -> str:
    lat_b = int(math.floor(lat / 10.0) * 10)
    lon_b = int(math.floor(lon / 10.0) * 10)
    return f"{lat_b:+03d}{lon_b:+04d}"


def load_dem_hgt(hgt_path: Path, lat: int, lon: int, grid_size: int = 0) -> np.ndarray:
    raw = np.fromfile(hgt_path, dtype=">i2")
    samples = int(math.isqrt(raw.size))
    if samples * samples != raw.size or samples not in (1201, 3601):
        raise ValueError(
            f"Unsupported HGT sample count in {hgt_path}: {samples}x{samples}; "
            "expected 1201x1201 or 3601x3601."
        )
    dem = raw.reshape((samples, samples)).astype(np.float32)
    dem[dem == -32768] = 0.0
    return np.flipud(dem).copy()

def sample_dem_vec(dem: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorised bilinear sample. x, y are arrays of native DEM coordinates."""
    max_i = dem.shape[0] - 1
    x = np.clip(x, 0.0, max_i)
    y = np.clip(y, 0.0, max_i)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, max_i)
    y1 = np.minimum(y0 + 1, max_i)
    wx = x - x0
    wy = y - y0
    a = (1.0 - wx) * dem[y0, x0] + wx * dem[y0, x1]
    b = (1.0 - wx) * dem[y1, x0] + wx * dem[y1, x1]
    return (1.0 - wy) * a + wy * b

def sample_dem(dem: np.ndarray, x: float, y: float) -> float:
    max_i = dem.shape[0] - 1
    x = min(max(float(x), 0.0), float(max_i))
    y = min(max(float(y), 0.0), float(max_i))
    x0, y0 = int(math.floor(x)), int(math.floor(y))
    x1, y1 = min(x0 + 1, max_i), min(y0 + 1, max_i)
    wx, wy = x - x0, y - y0
    a = (1.0 - wx) * float(dem[y0, x0]) + wx * float(dem[y0, x1])
    b = (1.0 - wx) * float(dem[y1, x0]) + wx * float(dem[y1, x1])
    return (1.0 - wy) * a + wy * b


def native_max_depth(samples: int, base_grid: int) -> int:
    intervals_per_base_cell = (samples - 1) / float(base_grid)
    return max(0, int(math.floor(math.log2(intervals_per_base_cell))))


def compute_slopes_deg(elev: np.ndarray, lat: int, grid_size: int = 0) -> np.ndarray:
    spacing_lat = 111_320.0 / (elev.shape[0] - 1)
    spacing_lon = spacing_lat * math.cos(math.radians(lat + 0.5))
    dz_dy, dz_dx = np.gradient(elev, spacing_lat, spacing_lon)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def classify_landcover_code(code: int, z: float, slope: float) -> str:
    if code == 80:
        return "water"
    if code == 70:
        return "ice_sheet" if slope < 8.0 and z < 1500.0 else "snow"
    if code == 50:
        if slope >= 15.0:
            return "urban_alt"
        return "urban_wet" if z < 150.0 else "urban"
    if code == 40:
        return "crops_mosaic" if slope >= 6.0 else "crops"
    if code in (10, 95):
        return "forest"
    if code == 90:
        return "wetland"
    if code == 20:
        return "shrub_arid" if z > 900.0 and slope < 10.0 else "shrub"
    if code in (30, 100):
        return "grass"
    if code == 60:
        if slope >= 32.0:
            return "rock"
        if z < 250.0 and slope < 4.0:
            return "sand"
        return "scree"
    return "grass"


def read_landcover_window(
    dataset: Optional["rasterio.io.DatasetReader"],
    lat: int,
    lon: int,
):
    if dataset is None:
        return None
    win = from_bounds(
        float(lon), float(lat), float(lon + 1), float(lat + 1),
        transform=dataset.transform
    ).round_offsets().round_lengths()
    win = win.intersection(rasterio.windows.Window(0, 0, dataset.width, dataset.height))
    if win.width <= 0 or win.height <= 0:
        return None
    return dataset.read(1, window=win), rasterio.windows.transform(win, dataset.transform)


def sample_landcover_code(landcover_data, lon: float, lat: float) -> Optional[int]:
    if landcover_data is None:
        return None
    band, transform = landcover_data
    rows, cols = rowcol(transform, [lon], [lat])
    r = int(np.clip(rows[0], 0, band.shape[0] - 1))
    c = int(np.clip(cols[0], 0, band.shape[1] - 1))
    return int(band[r, c])

def triangle_normal(v0, v1, v2) -> Tuple[float, float]:
    """
    Return (nx, nz) for a triangle whose vertices are (lon, lat, z) in
    degrees / metres.  X-Plane's PATCH_VERTEX takes the normal's X and Z
    components only; Y is derived from normalisation.
    """
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = m_per_deg_lat * math.cos(
        math.radians((v0[1] + v1[1] + v2[1]) / 3.0)
    )
    x0, y0, z0 = v0[0] * m_per_deg_lon, v0[1] * m_per_deg_lat, v0[2]
    x1, y1, z1 = v1[0] * m_per_deg_lon, v1[1] * m_per_deg_lat, v1[2]
    x2, y2, z2 = v2[0] * m_per_deg_lon, v2[1] * m_per_deg_lat, v2[2]
    ax, ay, az = x1 - x0, y1 - y0, z1 - z0
    bx, by, bz = x2 - x0, y2 - y0, z2 - z0
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    nx /= length
    ny /= length
    nz /= length
    # X-Plane expects the normal in its local frame: X east, Y up, Z north.
    # Our (x, y, z) is (east, north, up), so map to (X, Z) accordingly.
    return nx, ny

def write_dsf_txt(
    out_txt: Path,
    lat: int,
    lon: int,
    dem: np.ndarray,
    slopes: np.ndarray,
    landcover_data,
    terrain_defs: Dict[str, str],
    base_grid: int,
    elevation_error: float,
    slope_error: float,
    max_depth: int,
    refine_workers: int = 1,
    format_workers: int = 1,

) -> Tuple[int, int]:
    samples = dem.shape[0]
    intervals = samples - 1
    leaves = []

    # --- Vectorised quadtree refinement -------------------------------------
    if landcover_data is not None:
        lc_band, lc_transform = landcover_data
    else:
        lc_band, lc_transform = None, None

    seed_args = []
    for gy in range(base_grid):
        for gx in range(base_grid):
            x0 = gx * intervals / base_grid
            x1 = (gx + 1) * intervals / base_grid
            y0 = gy * intervals / base_grid
            y1 = (gy + 1) * intervals / base_grid
            seed_args.append((
                x0, y0, x1, y1, dem, slopes, lc_band, lc_transform,
                lon, lat, intervals, elevation_error, slope_error, max_depth,
            ))

    leaves = []
    if refine_workers > 1 and len(seed_args) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=refine_workers) as ex:
            for chunk in ex.map(_refine_seed, seed_args):
                leaves.extend(chunk)
    else:
        for sa in seed_args:
            leaves.extend(_refine_seed(sa))
    # -------------------------------------------------------------------------
    eps = 1e-6
    finest = intervals / float(base_grid) / float(2 ** max_depth)
    def snap(v: float) -> int:
        return int(round(v / finest))

    edge_map = defaultdict(list)
    for i, (x0, y0, x1, y1, depth) in enumerate(leaves):
        edge_map[("v", snap(x0))].append((i, y0, y1, "left"))
        edge_map[("v", snap(x1))].append((i, y0, y1, "right"))
        edge_map[("h", snap(y0))].append((i, x0, x1, "bottom"))
        edge_map[("h", snap(y1))].append((i, x0, x1, "top"))

    extra_points = [set() for _ in leaves]
    for (axis, coord_snapped), entries in edge_map.items():
        coord = coord_snapped * finest
        for a in range(len(entries)):
            ia, a0, a1, aside = entries[a]
            for b in range(a + 1, len(entries)):
                ib, b0, b1, bside = entries[b]
                if aside == bside:
                    continue
                lo, hi = max(a0, b0), min(a1, b1)
                if hi - lo <= eps:
                    continue
                if (a1-a0) > (b1-b0) + eps:
                    if axis == "v":
                        extra_points[ia].add((coord, b0))
                        extra_points[ia].add((coord, b1))
                    else:
                        extra_points[ia].add((b0, coord))
                        extra_points[ia].add((b1, coord))
                elif (b1-b0) > (a1-a0) + eps:
                    if axis == "v":
                        extra_points[ib].add((coord, a0))
                        extra_points[ib].add((coord, a1))
                    else:
                        extra_points[ib].add((a0, coord))
                        extra_points[ib].add((a1, coord))

    active_keys = ["water"] + [k for k in terrain_defs if k != "water"]
    used_keys = {"water"}

    # Each entry in patches_by_def is a list of triangles, where each
    # triangle is a tuple of three (lon, lat, z, nx, nz) vertices.
    patches_by_def = defaultdict(list)

    def classify_triangle(v0, v1, v2):
        """Classify a triangle by its centroid elevation / land-cover / slope."""
        cx = (v0[0] + v1[0] + v2[0]) / 3.0
        cy = (v0[1] + v1[1] + v2[1]) / 3.0
        cz = (v0[2] + v1[2] + v2[2]) / 3.0

        # Slope at the centroid (sample the precomputed slope grid).
        px = (cx - lon) * intervals
        py = (cy - lat) * intervals
        slope = sample_dem(slopes, px, py)

        code = sample_landcover_code(landcover_data, cx, cy)

        # Water takes priority: if the centroid is at/below sea level or the
        # land-cover raster says water, this triangle is water.
        if cz <= 0.0 or code == 80:
            return "water"
        if code is not None:
            return classify_landcover_code(code, cz, slope)
        if cz >= 3200.0:
            return "snow"
        if slope >= 28.0 or cz >= 1800.0:
            return "rock"
        if slope >= 12.0:
            return "shrub"
        return "grass"

    for i, (x0, y0, x1, y1, depth) in enumerate(leaves):
        xm, ym = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        bottom = sorted(
            [(px, py) for px, py in extra_points[i]
             if abs(py - y0) < eps and x0 + eps < px < x1 - eps],
            key=lambda p: p[0],
        )
        right = sorted(
            [(px, py) for px, py in extra_points[i]
             if abs(px - x1) < eps and y0 + eps < py < y1 - eps],
            key=lambda p: p[1],
        )
        top = sorted(
            [(px, py) for px, py in extra_points[i]
             if abs(py - y1) < eps and x0 + eps < px < x1 - eps],
            key=lambda p: p[0],
            reverse=True,
        )
        left = sorted(
            [(px, py) for px, py in extra_points[i]
             if abs(px - x0) < eps and y0 + eps < py < y1 - eps],
            key=lambda p: p[1],
            reverse=True,
        )
        perimeter = (
            [(x0, y0)] + bottom + [(x1, y0)] + right +
            [(x1, y1)] + top + [(x0, y1)] + left
        )

        # --- Batch all vertex samples for this leaf in one vectorised call. ---
        n = len(perimeter)
        # Vertex 0 is the centre; vertices 1..n are the perimeter in order.
        px_arr = np.empty(n + 1, dtype=np.float64)
        py_arr = np.empty(n + 1, dtype=np.float64)
        px_arr[0] = xm
        py_arr[0] = ym
        for k, (px, py) in enumerate(perimeter):
            px_arr[k + 1] = px
            py_arr[k + 1] = py

        pz_arr = np.maximum(0.0, sample_dem_vec(dem, px_arr, py_arr))
        plon_arr = lon + px_arr / intervals
        plat_arr = lat + py_arr / intervals

        # Triangle j uses (centre, perimeter[j+1], perimeter[j]) with
        # wrap-around on the perimeter (the winding is centre→p1→p0 to
        # match the existing CCW convention).
        centre_x, centre_y, centre_z = float(plon_arr[0]), float(plat_arr[0]), float(pz_arr[0])

        for j in range(n):
            i1 = 1 + j
            i2 = 1 + ((j + 1) % n)

            v0 = (centre_x, centre_y, centre_z)
            v1 = (float(plon_arr[i2]), float(plat_arr[i2]), float(pz_arr[i2]))
            v2 = (float(plon_arr[i1]), float(plat_arr[i1]), float(pz_arr[i1]))

            bucket = classify_triangle(v0, v1, v2)
            used_keys.add(bucket)

            nx, nz = triangle_normal(v0, v1, v2)
            patches_by_def[bucket].append((
                (v0[0], v0[1], v0[2], nx, nz),
                (v1[0], v1[1], v1[2], nx, nz),
                (v2[0], v2[1], v2[2], nx, nz),
            ))

    active_keys = [k for k in active_keys if k in used_keys]
    def_to_idx = {k: i for i, k in enumerate(active_keys)}
    # Re-key patches_by_def from bucket name to terrain-def index.
    patches_by_def = {
        def_to_idx[k]: v for k, v in patches_by_def.items()
    }

    header = [
        f"PROPERTY sim/west {lon}",
        f"PROPERTY sim/east {lon + 1}",
        f"PROPERTY sim/south {lat}",
        f"PROPERTY sim/north {lat + 1}",
        "PROPERTY sim/planet earth",
        "PROPERTY sim/creation_agent BareMeshBuilderAdaptive",
        "PROPERTY sim/overlay 0",
    ]
    for key in active_keys:
        header.append(f"TERRAIN_DEF {terrain_defs[key]}")

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    triangle_count = 0
    patch_items = list(patches_by_def.items())
    with out_txt.open("w", encoding="utf-8") as f:
        f.write("\n".join(header))
        f.write("\n\n")

        if format_workers > 1 and len(patch_items) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=format_workers) as ex:
                # ex.map preserves input order, so patches are written in the
                # same order as before and the DSF stays byte-identical.
                for chunk, ntris in ex.map(_format_patch, patch_items):
                    f.write(chunk)
                    f.write("\n")
                    triangle_count += ntris
        else:
            for item in patch_items:
                chunk, ntris = _format_patch(item)
                f.write(chunk)
                f.write("\n")
                triangle_count += ntris
    return len(leaves), triangle_count


def compile_dsf(dsftool: Path, txt_path: Path, dsf_path: Path) -> None:
    dsf_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(dsftool), "--text2dsf", str(txt_path), str(dsf_path)],
        check=True,
    )


def collect_hgt_inputs(hgt_args: List[Path], hgt_dir: Optional[Path]) -> List[Path]:
    paths: List[Path] = list(hgt_args)
    if hgt_dir is not None:
        paths.extend(sorted(hgt_dir.rglob("*.hgt")))
    seen = set()
    unique: List[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    if not unique:
        raise ValueError("Provide at least one .hgt file via --hgt or --hgt-dir.")
    return unique


def build_single_tile(
    hgt_path: Path,
    tile_override: Optional[str],
    landcover: LandcoverCatalog,
    base_grid: int,
    elevation_error: float,
    slope_error: float,
    out_dir: Path,
    scenery_name: str,
    dsftool: Optional[Path],
    apt_dat: Optional[Path] = None,
    osm_airports: bool = False,
    airport_flatten_radius: float = 500.0,
    extra_airports: Optional[List[Airport]] = None,
    refine_workers: int = 1,
    format_workers: int = 1,


) -> None:
    if tile_override is not None:
        lat, lon = parse_tile_origin(tile_override)
        tile = f"{lat:+03d}{lon:+04d}"
    else:
        tile, lat, lon = infer_tile_from_hgt(hgt_path)

    elev = load_dem_hgt(hgt_path, lat, lon)

    # --- Airport flattening -------------------------------------------------
    airports: List[Airport] = []
    if apt_dat is not None and apt_dat.is_file():
        all_apts = parse_apt_dat(apt_dat)
        # Filter to tile bbox
        for ap in all_apts:
            bb = ap.bbox()
            if bb is None:
                continue
            w, s, e, n = bb
            if e < lon or w > lon + 1 or n < lat or s > lat + 1:
                continue
            airports.append(ap)
    if osm_airports:
        airports.extend(query_osm_airports(lat, lon))
    if extra_airports:
        airports.extend(extra_airports)
    if airports:
        changed = apply_airport_flattening(
            elev, lat, lon, airports, fallback_radius_m=airport_flatten_radius
        )
        print(f"[{tile}] Airports: {len(airports)}, DEM cells flattened: {changed:,}")
    # -----------------------------------------------------------------------

    slopes = compute_slopes_deg(elev, lat)
    max_depth = native_max_depth(elev.shape[0], base_grid)

    match = landcover.match_for_tile(lat, lon)
    lc_path, lc_ds = match if match is not None else (None, None)
    landcover_data = read_landcover_window(lc_ds, lat, lon)

    txt_path = out_dir / "txt" / f"{tile}.txt"
    leaf_count, triangle_count = write_dsf_txt(
        out_txt=txt_path,
        lat=lat,
        lon=lon,
        dem=elev,
        slopes=slopes,
        landcover_data=landcover_data,
        terrain_defs=DEFAULT_TERRAIN_DEFS,
        base_grid=base_grid,
        elevation_error=elevation_error,
        slope_error=slope_error,
        max_depth=max_depth,
        refine_workers=refine_workers,
        format_workers=format_workers

    )

    lc_label = lc_path.name if lc_path is not None else "heuristic-fallback"
    print(f"[{tile}] Wrote adaptive DSF text: {txt_path}")
    print(f"[{tile}] Land cover: {lc_label}")
    print(f"[{tile}] HGT resolution: {elev.shape[0]} x {elev.shape[1]}")
    print(f"[{tile}] Maximum subdivision depth: {max_depth}")
    print(f"[{tile}] Mesh cells: {leaf_count:,}")
    print(f"[{tile}] Triangles: {triangle_count:,}")

    if dsftool is not None:
        bucket_dir = format_dsf_bucket(lat, lon)
        dsf_path = (
            out_dir / "Custom Scenery" / scenery_name
            / "Earth nav data" / bucket_dir / f"{tile}.dsf"
        )
        compile_dsf(dsftool, txt_path, dsf_path)
        print(f"[{tile}] Compiled DSF: {dsf_path}")

def _precompute_airports(args, hgt_files):
    """Query OSM once per tile in the parent process. Returns a dict
    keyed by tile string so workers can look up their own airports."""
    by_tile = {}
    if not args.osm_airports:
        return by_tile
    for hgt_path in hgt_files:
        if args.tile is not None:
            lat, lon = parse_tile_origin(args.tile)
            tile = args.tile
        else:
            tile, lat, lon = infer_tile_from_hgt(hgt_path)
        try:
            aps = query_osm_airports(lat, lon)
        except Exception as e:
            print(f"[{tile}] OSM airport query failed: {e}")
            aps = []
        by_tile[tile] = aps
    return by_tile

_VERTEX_FMT = "PATCH_VERTEX %.8f %.8f %.2f %.6f %.6f"

def _format_patch(args):
    """Format one patch into a string chunk (no trailing newline)."""
    t_idx, tris = args
    chunk = [
        f"BEGIN_PATCH {t_idx} 0.000000 -1.000000 1 5",
        "BEGIN_PRIMITIVE 0",
    ]
    fmt = _VERTEX_FMT
    for tri in tris:
        for vx, vy, vz, nx, nz in tri:
            chunk.append(fmt % (vx, vy, vz, nx, nz))
    chunk.append("END_PRIMITIVE")
    chunk.append("END_PATCH")
    return "\n".join(chunk), len(tris)

def _refine_seed(args):
    """
    Refine one top-level base cell into its leaf set.
    args = (x0, y0, x1, y1, dem, slopes, landcover_band, landcover_transform,
            lon, lat, intervals, elevation_error, slope_error, max_depth)
    Returns a list of (x0, y0, x1, y1, depth) tuples.
    """
    (x0, y0, x1, y1, dem, slopes, lc_band, lc_transform,
     lon, lat, intervals, elevation_error, slope_error, max_depth) = args

    cells = np.array([[x0, y0, x1, y1]], dtype=np.float64)
    leaf_chunks = []

    def lc_codes_vec(lons, lats):
        if lc_band is None:
            return None
        rows, cols = rowcol(lc_transform, lons.tolist(), lats.tolist())
        rows = np.clip(np.asarray(rows), 0, lc_band.shape[0] - 1)
        cols = np.clip(np.asarray(cols), 0, lc_band.shape[1] - 1)
        return lc_band[rows, cols]

    for depth in range(max_depth + 1):
        if cells.shape[0] == 0:
            break
        cx0, cy0, cx1, cy1 = cells[:, 0], cells[:, 1], cells[:, 2], cells[:, 3]
        xm = 0.5 * (cx0 + cx1)
        ym = 0.5 * (cy0 + cy1)

        z00 = sample_dem_vec(dem, cx0, cy0)
        z10 = sample_dem_vec(dem, cx1, cy0)
        z01 = sample_dem_vec(dem, cx0, cy1)
        z11 = sample_dem_vec(dem, cx1, cy1)
        z_actual = sample_dem_vec(dem, xm, ym)
        err = np.abs(z_actual - 0.25 * (z00 + z10 + z01 + z11))

        sv = np.stack([
            sample_dem_vec(slopes, xm, ym),
            sample_dem_vec(slopes, (3*cx0 + cx1) / 4.0, ym),
            sample_dem_vec(slopes, (cx0 + 3*cx1) / 4.0, ym),
            sample_dem_vec(slopes, xm, (3*cy0 + cy1) / 4.0),
            sample_dem_vec(slopes, xm, (cy0 + 3*cy1) / 4.0),
        ], axis=1)
        slope_range = sv.max(axis=1) - sv.min(axis=1)

        if lc_band is not None:
            lons = np.concatenate([
                lon + xm / intervals,
                lon + (cx0 + 0.1*(cx1-cx0)) / intervals,
                lon + (cx0 + 0.9*(cx1-cx0)) / intervals,
                lon + (cx0 + 0.1*(cx1-cx0)) / intervals,
                lon + (cx0 + 0.9*(cx1-cx0)) / intervals,
            ])
            lats = np.concatenate([
                lat + ym / intervals,
                lat + (cy0 + 0.1*(cy1-cy0)) / intervals,
                lat + (cy0 + 0.1*(cy1-cy0)) / intervals,
                lat + (cy0 + 0.9*(cy1-cy0)) / intervals,
                lat + (cy0 + 0.9*(cy1-cy0)) / intervals,
            ])
            codes5 = lc_codes_vec(lons, lats).reshape(5, -1)
            lc_change = (codes5.max(axis=0) != codes5.min(axis=0))
        else:
            lc_change = np.zeros(cells.shape[0], dtype=bool)

        split = (err > elevation_error) | (slope_range > slope_error) | lc_change
        if depth == max_depth:
            split[:] = False

        keep = ~split
        if keep.any():
            leaf_chunks.append(np.column_stack([
                cells[keep], np.full(int(keep.sum()), depth)
            ]))
        if not split.any():
            break

        s = cells[split]
        sxm = 0.5 * (s[:, 0] + s[:, 2])
        sym = 0.5 * (s[:, 1] + s[:, 3])
        children = np.empty((4 * s.shape[0], 4), dtype=np.float64)
        children[0::4] = np.stack([s[:,0], s[:,1], sxm, sym], axis=1)
        children[1::4] = np.stack([sxm,    s[:,1], s[:,2], sym], axis=1)
        children[2::4] = np.stack([s[:,0], sym,    sxm, s[:,3]], axis=1)
        children[3::4] = np.stack([sxm,    sym,    s[:,2], s[:,3]], axis=1)
        cells = children

    if leaf_chunks:
        arr = np.vstack(leaf_chunks)
        return [(float(a), float(b), float(c), float(d), int(e))
                for a, b, c, d, e in arr]
    return []


def _worker(args):
    """Top-level worker for ProcessPoolExecutor. Must be picklable."""
    (
        hgt_path, tile_override, landcover_single, landcover_dir,
        base_grid, elevation_error, slope_error,
        out_dir, scenery_name, dsftool,
        apt_dat, osm_airports, airport_flatten_radius,
        precomputed_airports,
        refine_workers,
        format_workers
    ) = args

    # Each worker opens its own rasterio datasets. This avoids sharing
    # handles across processes and survives fork/spawn on all platforms.
    catalog = LandcoverCatalog(
        single_path=landcover_single,
        dir_path=landcover_dir,
    )
    try:
        build_single_tile(
            hgt_path=hgt_path,
            tile_override=tile_override,
            landcover=catalog,
            base_grid=base_grid,
            elevation_error=elevation_error,
            slope_error=slope_error,
            out_dir=out_dir,
            scenery_name=scenery_name,
            dsftool=dsftool,
            apt_dat=apt_dat,
            osm_airports=False,           # already queried in parent
            airport_flatten_radius=airport_flatten_radius,
            extra_airports=precomputed_airports,
            refine_workers=refine_workers,
            format_workers=format_workers
        )
    finally:
        catalog.close()
    return str(hgt_path)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build adaptive bare-mesh DSFs from one or more HGT tiles."
    )
    parser.add_argument("--hgt", nargs="*", type=Path, default=[], help="One or more 1x1 degree HGT files")
    parser.add_argument("--hgt-dir", type=Path, default=None, help="Directory of extracted HGT files")
    parser.add_argument("--tile", default=None, help="Override tile origin (single HGT only)")
    parser.add_argument("--landcover", type=Path, default=None, help="Single GeoTIFF land-cover file")
    parser.add_argument("--landcover-dir", type=Path, default=None, help="Directory of GeoTIFF/VRT land-cover tiles")

    parser.add_argument("--apt-dat", type=Path, default=None, help="apt.dat for airport flattening")
    parser.add_argument("--osm-airports", action="store_true", help="Query OSM Overpass for aerodromes")
    parser.add_argument("--airport-flatten-radius", type=float, default=500.0,
                        help="Fallback radius in metres when only a point is available (default 500)")

    parser.add_argument("--base-grid", "--grid-size", dest="base_grid", type=int, default=8)
    parser.add_argument("--elevation-error", type=float, default=15.0)
    parser.add_argument("--slope-error", type=float, default=8.0)
    parser.add_argument("--out-dir", type=Path, default=Path("build_dsf"))
    parser.add_argument("--scenery-name", default="zBareMesh_Batch")
    parser.add_argument("--jobs", type=int, default=0,
                        help="Number of worker processes (0 = auto).")
    parser.add_argument("--dsftool", type=Path, default=None)
    parser.add_argument("--refine-jobs", type=int, default=1,
                        help="Worker processes for quadtree refinement within a tile (default 1).")
    parser.add_argument("--format-jobs", type=int, default=1,
                        help="Threads for patch string formatting within a tile (default 1).")

    args = parser.parse_args()
    if args.base_grid < 1:
        parser.error("--base-grid must be at least 1.")
    if args.elevation_error < 0:
        parser.error("--elevation-error cannot be negative.")
    if args.slope_error < 0:
        parser.error("--slope-error cannot be negative.")

    hgt_files = collect_hgt_inputs(args.hgt, args.hgt_dir)
    if args.tile is not None and len(hgt_files) != 1:
        parser.error("--tile can only be used when processing a single HGT file.")

        # Precompute OSM airports serially in the parent process. Overpass
    # explicitly asks clients not to run parallel queries, so this stays
    # serial even when --jobs > 1.
    osm_by_tile = _precompute_airports(args, hgt_files)

    jobs = []
    for hgt_path in hgt_files:
        if args.tile is not None:
            lat, lon = parse_tile_origin(args.tile)
            tile = args.tile
        else:
            tile, lat, lon = infer_tile_from_hgt(hgt_path)
        jobs.append((
            hgt_path,
            args.tile,
            args.landcover,
            args.landcover_dir,
            args.base_grid,
            args.elevation_error,
            args.slope_error,
            args.out_dir,
            args.scenery_name,
            args.dsftool,
            args.apt_dat,
            False,                       # osm_airports handled in parent
            args.airport_flatten_radius,
            osm_by_tile.get(tile, []),
            args.refine_jobs,
            args.format_jobs
        ))

    workers = args.jobs if args.jobs > 0 else (os.cpu_count() or 1)
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_worker, j): j[0] for j in jobs}
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    print(f"[ERROR] {futures[fut]}: {e}")
    else:
        for j in jobs:
            _worker(j)

if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Build X-Plane 11 base-mesh DSF text files (.txt) from one or more 1x1 degree
DEM (.hgt) tiles and optional land-cover GeoTIFF(s) (e.g., ESA WorldCover),
then optionally compile them with DSFTool.

Dependencies:
    pip install numpy rasterio
    optional: pip install requests   (for --osm-airports, --osm-coastlines)

Airport flattening:
    --apt-dat PATH        apt.dat (X-Plane airport data). Row 130 boundaries
                          are used to flatten terrain inside each airport.
    --osm-airports        Also query OSM Overpass for aerodromes not in apt.dat
    --airport-flatten-radius M
                          Fallback radius (metres) when only a point is known.

OSM coastlines:
    --osm-coastlines      Query OSM Overpass for natural=coastline ways and use
                          them to classify water/land, splitting triangles that
                          straddle the coastline.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

OVERPASS_URL = "https://overpass.private.coffee/api/interpreter"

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
    def __init__(
        self,
        name: str,
        boundary: Optional[List[Tuple[float, float]]] = None,
        point: Optional[Tuple[float, float]] = None,
        elevation: Optional[float] = None,
    ) -> None:
        self.name = name
        self.boundary = boundary
        self.point = point
        self.elevation = elevation

    def bbox(self) -> Optional[Tuple[float, float, float, float]]:
        pts = self.boundary or ([self.point] if self.point else [])
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)


def parse_apt_dat(path: Path) -> List[Airport]:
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
            if in_apt and current_boundary is not None:
                airports.append(Airport(
                    name=current_name or "unknown",
                    boundary=current_boundary,
                    elevation=current_elev_m,
                ))
            current_boundary = None
            current_elev_m = None
            current_name = None
            try:
                current_elev_m = float(parts[1]) * 0.3048
            except (ValueError, IndexError):
                pass
            if len(parts) >= 5:
                current_name = " ".join(parts[4:])
            in_apt = True

        elif code == 130 and in_apt:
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
                        current_boundary.append((float(nparts[1]), float(nparts[2])))
                    except (ValueError, IndexError):
                        pass
                    i += 1
                else:
                    break
            continue

        i += 1

    if in_apt and current_boundary is not None:
        airports.append(Airport(
            name=current_name or "unknown",
            boundary=current_boundary,
            elevation=current_elev_m,
        ))
    return airports


def query_osm_airports(lat: int, lon: int, timeout: float = 30.0) -> List[Airport]:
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
        OVERPASS_URL,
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
        elev_m = None
        ele = tags.get("ele")
        if ele is not None:
            try:
                elev_m = float(str(ele).replace(",", "."))
            except ValueError:
                elev_m = None

        if el["type"] == "node":
            out.append(Airport(
                name=name,
                point=(float(el["lon"]), float(el["lat"])),
                elevation=elev_m,
            ))
        elif el["type"] == "way" and el.get("geometry"):
            pts = [(float(g["lon"]), float(g["lat"])) for g in el["geometry"]]
            if len(pts) >= 3:
                out.append(Airport(name=name, boundary=pts, elevation=elev_m))
        elif el["type"] == "relation" and el.get("members"):
            pts: List[Tuple[float, float]] = []
            for m in el["members"]:
                if m.get("role") == "outer" and m.get("geometry"):
                    for g in m["geometry"]:
                        p = (float(g["lon"]), float(g["lat"]))
                        if not pts or pts[-1] != p:
                            pts.append(p)
            if len(pts) >= 3:
                out.append(Airport(name=name, boundary=pts, elevation=elev_m))
    return out


# ---------------------------------------------------------------------------
# OSM coastlines
# ---------------------------------------------------------------------------

class CoastlineIndex:
    """Holds coastline polylines (list of (lon, lat) points) for one tile."""

    def __init__(self, polylines: List[List[Tuple[float, float]]]) -> None:
        self.polylines = polylines

    @staticmethod
    def empty() -> "CoastlineIndex":
        return CoastlineIndex([])

    def __bool__(self) -> bool:
        return bool(self.polylines)

    def segments(self) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        segs = []
        for pl in self.polylines:
            for i in range(len(pl) - 1):
                segs.append((pl[i], pl[i + 1]))
        return segs


def query_osm_coastlines(lat: int, lon: int, timeout: float = 30.0) -> CoastlineIndex:
    """Query Overpass for natural=coastline ways in the tile."""
    if requests is None:
        raise RuntimeError("requests is required for --osm-coastlines.")
    south, west, north, east = lat, lon, lat + 1, lon + 1
    query = (
        "[out:json][timeout:25];"
        "("
        f'way["natural"="coastline"]({south},{west},{north},{east});'
        f'relation["natural"="coastline"]({south},{west},{north},{east});'
        ");"
        "out geom;"
    )
    resp = requests.post(
        OVERPASS_URL,
        data={"data": query},
        headers={"User-Agent": "XPlaneBareMeshBuilder/1.0 (helpertech83@gmail.com)"},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()

    polylines: List[List[Tuple[float, float]]] = []
    for el in data.get("elements", []):
        if el["type"] == "way" and el.get("geometry"):
            pts = [(float(g["lon"]), float(g["lat"])) for g in el["geometry"]]
            if len(pts) >= 2:
                polylines.append(pts)
        elif el["type"] == "relation" and el.get("members"):
            for m in el["members"]:
                if m.get("geometry"):
                    pts = [(float(g["lon"]), float(g["lat"])) for g in m["geometry"]]
                    if len(pts) >= 2:
                        polylines.append(pts)
    return CoastlineIndex(polylines)


def _cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def point_is_water_side(lon: float, lat: float, index: CoastlineIndex) -> bool:
    """
    OSM coastline convention: walking along the way, land is on the left,
    water is on the right. Return True if the point is on the water side
    of the nearest coastline segment (by signed perpendicular distance).

    This is approximate: for a point far from the coastline the nearest
    segment is used. Near the coast this is exactly the right answer.
    """
    if not index:
        return False
    p = (lon, lat)
    best_dist = float("inf")
    best_side = None
    for (a, b) in index.segments():
        # Signed distance: positive if p is to the right of a->b.
        cross = _cross(a, b, p)
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        seg_len = math.hypot(dx, dy)
        if seg_len == 0:
            continue
        # Perpendicular distance to the infinite line.
        dist = abs(cross) / seg_len
        if dist < best_dist:
            best_dist = dist
            # Right-hand side = cross < 0 in standard math convention
            # (because y is north, x is east).  OSM says water is on the
            # right, so water side is cross < 0.
            best_side = cross < 0
    return bool(best_side)


def _seg_intersect(
    p1: Tuple[float, float], p2: Tuple[float, float],
    p3: Tuple[float, float], p4: Tuple[float, float],
) -> Optional[Tuple[float, float, float, float]]:
    """
    Segment-segment intersection. Returns (t, u, ix, iy) where t is the
    parameter along p1->p2, u along p3->p4, and (ix, iy) the intersection
    point. Returns None if no intersection within (0,1) for both.
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-18:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        ix = x1 + t * (x2 - x1)
        iy = y1 + t * (y2 - y1)
        return t, u, ix, iy
    return None


def _tri_area2(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_in_tri(p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> bool:
    d1 = _tri_area2(p, a, b)
    d2 = _tri_area2(p, b, c)
    d3 = _tri_area2(p, c, a)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def split_triangle_at_coastline(
    v0: Tuple[float, float, float],
    v1: Tuple[float, float, float],
    v2: Tuple[float, float, float],
    index: CoastlineIndex,
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], bool]]:
    """
    Given a triangle with vertices (lon, lat, z), split it along any
    coastline segment that crosses its edges. Returns a list of sub-triangles
    (v_a, v_b, v_c, is_water).  If no coastline crosses, returns the original
    triangle with is_water determined by the centroid.

    The splitting is done by finding all edge-intersection points along the
    triangle perimeter and re-triangulating as a fan from the first corner.
    This is an approximation: it produces up to 4 sub-triangles for a single
    coastline crossing, enough for most base-mesh triangles.
    """
    p0 = (v0[0], v0[1])
    p1 = (v1[0], v1[1])
    p2 = (v2[0], v2[1])
    tri = (p0, p1, p2)
    edges = [(p0, p1), (p1, p2), (p2, p0)]

    # Collect intersection points along the perimeter.
    hits: List[Tuple[int, float, float, float]] = []  # (edge_index, t, ix, iy)
    for seg in index.segments():
        for ei, (a, b) in enumerate(edges):
            r = _seg_intersect(a, b, seg[0], seg[1])
            if r is not None:
                t, _u, ix, iy = r
                hits.append((ei, t, ix, iy))

    if not hits:
        # No crossing — classify by centroid.
        cx = (v0[0] + v1[0] + v2[0]) / 3.0
        cy = (v0[1] + v1[1] + v2[1]) / 3.0
        is_water = point_is_water_side(cx, cy, index)
        return [(v0, v1, v2, is_water)]

    # Interpolate z at each intersection point.
    def z_at(a, b, t):
        return a[2] + t * (b[2] - a[2])

    # Build the augmented perimeter in order (corner, hits on edge 0, corner, ...).
    # For simplicity, only handle the common case of one or two distinct hits.
    unique_hits = []
    for h in hits:
        if not any(abs(h[2] - u[2]) < 1e-9 and abs(h[3] - u[3]) < 1e-9 for u in unique_hits):
            unique_hits.append(h)
    unique_hits.sort(key=lambda h: (h[0], h[1]))

    if len(unique_hits) < 2:
        # One hit only — nearly tangent.  Fall back to centroid classification.
        cx = (v0[0] + v1[0] + v2[0]) / 3.0
        cy = (v0[1] + v1[1] + v2[1]) / 3.0
        is_water = point_is_water_side(cx, cy, index)
        return [(v0, v1, v2, is_water)]

    # Take the first two hits and split the triangle along the line
    # between them.  This handles the common "coastline crosses two edges"
    # case; more complex cases fall back to the centroid classification.
    h1 = unique_hits[0]
    h2 = unique_hits[1]
    e1, t1 = h1[0], h1[1]
    e2, t2 = h2[0], h2[1]

    # If both hits are on the same edge, the coastline touches at a vertex —
    # fall back to centroid classification.
    if e1 == e2:
        cx = (v0[0] + v1[0] + v2[0]) / 3.0
        cy = (v0[1] + v1[1] + v2[1]) / 3.0
        is_water = point_is_water_side(cx, cy, index)
        return [(v0, v1, v2, is_water)]

    # Interpolate the z values at the two hits.
    a1, b1 = edges[e1]
    a2, b2 = edges[e2]
    # Find the original vertex indices for z interpolation.
    def vertex_at(p):
        for k, v in enumerate((v0, v1, v2)):
            if abs(v[0] - p[0]) < 1e-9 and abs(v[1] - p[1]) < 1e-9:
                return k
        return None
    k1a = vertex_at(a1)
    k1b = vertex_at(b1)
    k2a = vertex_at(a2)
    k2b = vertex_at(b2)
    z1 = v0[2] if k1a == 0 else (v1[2] if k1a == 1 else v2[2])
    z1b = v0[2] if k1b == 0 else (v1[2] if k1b == 1 else v2[2])
    z2 = v0[2] if k2a == 0 else (v1[2] if k2a == 1 else v2[2])
    z2b = v0[2] if k2b == 0 else (v1[2] if k2b == 1 else v2[2])
    iz1 = z1 + t1 * (z1b - z1)
    iz2 = z2 + t2 * (z2b - z2)

    P1 = (h1[2], h1[3], iz1)
    P2 = (h2[2], h2[3], iz2)

    # The two hits divide the triangle into two parts. Determine which
    # original vertex is "isolated" by the split: it's the one not on
    # either edge's endpoints.
    # Edges (e1, e2) share a vertex if they are adjacent in (0,1), (1,2), (2,0).
    # The isolated vertex is the third one.
    if (e1, e2) in ((0, 1), (1, 0)):
        isolated = 2
    elif (e1, e2) in ((1, 2), (2, 1)):
        isolated = 0
    else:
        isolated = 1

    V = (v0, v1, v2)
    A = V[isolated]

    # Order P1, P2 so the sub-triangle (A, P?, P?) has positive area.
    if _tri_area2((A[0], A[1]), (P1[0], P1[1]), (P2[0], P2[1])) < 0:
        P1, P2 = P2, P1

    sub1 = (A, P1, P2)
    # Second part is the remaining quadrilateral, split along a diagonal.
    # The four remaining vertices are: the other two original corners + P1, P2.
    others = [V[k] for k in range(3) if k != isolated]
    # Order them around the perimeter: isolated -> ... -> P1 ... -> P2 ... -> isolated
    # For simplicity, emit two triangles from a fan over the quad.
    Q1, Q2 = others
    if _tri_area2((P1[0], P1[1]), (Q1[0], Q1[1]), (Q2[0], Q2[1])) > 0:
        sub2 = (P1, Q1, Q2)
        sub3 = (P1, Q2, P2)
    else:
        sub2 = (P1, Q2, Q1)
        sub3 = (P1, P2, Q2)

    # Classify each sub-triangle by centroid.
    result = []
    for sub in (sub1, sub2, sub3):
        if len(sub) != 3:
            continue
        cx = (sub[0][0] + sub[1][0] + sub[2][0]) / 3.0
        cy = (sub[0][1] + sub[1][1] + sub[2][1]) / 3.0
        is_water = point_is_water_side(cx, cy, index)
        result.append((sub[0], sub[1], sub[2], is_water))
    return result


# ---------------------------------------------------------------------------
# Airport flattening
# ---------------------------------------------------------------------------

def point_in_poly(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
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
    samples = dem.shape[0]
    intervals = samples - 1
    total = 0

    lons = np.linspace(lon, lon + 1, samples)
    lats = np.linspace(lat, lat + 1, samples)

    for ap in airports:
        bbox = ap.bbox()
        if bbox is None:
            continue
        w, s, e, n = bbox
        if e < lon or w > lon + 1 or n < lat or s > lat + 1:
            continue

        i0 = max(0, int(np.searchsorted(lons, w, side="left")))
        i1 = min(samples, int(np.searchsorted(lons, e, side="right")))
        j0 = max(0, int(np.searchsorted(lats, s, side="left")))
        j1 = min(samples, int(np.searchsorted(lats, n, side="right")))
        if i1 <= i0 or j1 <= j0:
            continue

        target = ap.elevation
        if target is None:
            if ap.point is not None:
                px = (ap.point[0] - lon) * intervals
                py = (ap.point[1] - lat) * intervals
                target = float(sample_dem(dem, px, py))
            else:
                target = float(np.median(dem[j0:j1, i0:i1]))
        if target is None:
            continue

        if ap.boundary:
            xs = lons[i0:i1]
            ys = lats[j0:j1]
            X, Y = np.meshgrid(xs, ys)
            mask = np.zeros_like(X, dtype=bool)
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
            if ap.point is None:
                continue
            cx = (ap.point[0] - lon) * intervals
            cy = (ap.point[1] - lat) * intervals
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
# Helpers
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

    def match_for_tile(self, lat: int, lon: int):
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
        raise ValueError(f"Cannot infer tile origin from {hgt_path.name}; pass --tile for a single file.")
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


def read_landcover_window(dataset, lat: int, lon: int):
    if dataset is None:
        return None
    win = from_bounds(
        float(lon), float(lat), float(lon + 1), float(lat + 1),
        transform=dataset.transform,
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
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = m_per_deg_lat * math.cos(math.radians((v0[1] + v1[1] + v2[1]) / 3.0))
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
    return nx, ny


# ---------------------------------------------------------------------------
# Refinement seed worker
# ---------------------------------------------------------------------------

def _refine_seed(args):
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


# ---------------------------------------------------------------------------
# DSF writer
# ---------------------------------------------------------------------------

_VERTEX_FMT = "PATCH_VERTEX %.8f %.8f %.2f %.6f %.6f"


def _format_patch(args):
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
    coastline_index: Optional[CoastlineIndex] = None,
    refine_workers: int = 1,
    format_workers: int = 1,
) -> Tuple[int, int]:
    samples = dem.shape[0]
    intervals = samples - 1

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

    leaves: List[Tuple[float, float, float, float, int]] = []
    if refine_workers > 1 and len(seed_args) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=refine_workers) as ex:
            for chunk in ex.map(_refine_seed, seed_args):
                leaves.extend(chunk)
    else:
        for sa in seed_args:
            leaves.extend(_refine_seed(sa))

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
    patches_by_def = defaultdict(list)
    coastline = coastline_index

    def classify_triangle_centroid(v0, v1, v2):
        cx = (v0[0] + v1[0] + v2[0]) / 3.0
        cy = (v0[1] + v1[1] + v2[1]) / 3.0
        cz = (v0[2] + v1[2] + v2[2]) / 3.0
        px = (cx - lon) * intervals
        py = (cy - lat) * intervals
        slope = sample_dem(slopes, px, py)
        code = sample_landcover_code(landcover_data, cx, cy)

        # OSM coastline takes priority if provided.
        if coastline is not None and bool(coastline):
            if point_is_water_side(cx, cy, coastline):
                return "water"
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

        n = len(perimeter)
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

        centre_x = float(plon_arr[0])
        centre_y = float(plat_arr[0])
        centre_z = float(pz_arr[0])

        for j in range(n):
            i1 = 1 + j
            i2 = 1 + ((j + 1) % n)
            v0 = (centre_x, centre_y, centre_z)
            v1 = (float(plon_arr[i2]), float(plat_arr[i2]), float(pz_arr[i2]))
            v2 = (float(plon_arr[i1]), float(plat_arr[i1]), float(pz_arr[i1]))

            if coastline is not None and bool(coastline):
                subs = split_triangle_at_coastline(v0, v1, v2, coastline)
            else:
                bucket = classify_triangle_centroid(v0, v1, v2)
                subs = [(v0, v1, v2, bucket == "water")]

            for (sv0, sv1, sv2, is_water) in subs:
                if is_water:
                    bucket = "water"
                else:
                    bucket = classify_triangle_centroid(sv0, sv1, sv2)
                used_keys.add(bucket)
                nx, nz = triangle_normal(sv0, sv1, sv2)
                patches_by_def[bucket].append((
                    (sv0[0], sv0[1], sv0[2], nx, nz),
                    (sv1[0], sv1[1], sv1[2], nx, nz),
                    (sv2[0], sv2[1], sv2[2], nx, nz),
                ))

    active_keys = [k for k in active_keys if k in used_keys]
    def_to_idx = {k: i for i, k in enumerate(active_keys)}
    patches_by_def = {def_to_idx[k]: v for k, v in patches_by_def.items()}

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


# ---------------------------------------------------------------------------
# Compile / collection
# ---------------------------------------------------------------------------

def compile_dsf(dsftool: Path, txt_path: Path, dsf_path: Path) -> None:
    dsf_path.parent.mkdir(parents=True, exist_ok=True)
    exe = str(dsftool)
    if not Path(exe).is_file():
        candidate = Path.cwd() / exe
        if candidate.is_file():
            exe = str(candidate.resolve())
        else:
            import shutil
            found = shutil.which(exe)
            if found is None:
                raise FileNotFoundError(f"DSFTool not found: {exe!r}")
            exe = found
    subprocess.run([exe, "--text2dsf", str(txt_path), str(dsf_path)], check=True)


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


# ---------------------------------------------------------------------------
# Per-tile builder
# ---------------------------------------------------------------------------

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
    osm_coastlines: bool = False,
    precomputed_coastlines: Optional[CoastlineIndex] = None,
    refine_workers: int = 1,
    format_workers: int = 1,
) -> None:
    if tile_override is not None:
        lat, lon = parse_tile_origin(tile_override)
        tile = f"{lat:+03d}{lon:+04d}"
    else:
        tile, lat, lon = infer_tile_from_hgt(hgt_path)

    elev = load_dem_hgt(hgt_path, lat, lon)

    # --- Airport flattening ---
    airports: List[Airport] = []
    if apt_dat is not None and apt_dat.is_file():
        all_apts = parse_apt_dat(apt_dat)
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

    # --- Coastline ---
    coastline: Optional[CoastlineIndex] = precomputed_coastlines
    if coastline is None and osm_coastlines:
        try:
            coastline = query_osm_coastlines(lat, lon)
        except Exception as e:
            print(f"[{tile}] OSM coastline query failed: {e}")
            coastline = CoastlineIndex.empty()
    if coastline is not None:
        seg_count = len(coastline.segments())
        print(f"[{tile}] Coastline segments: {seg_count}")

    slopes = compute_slopes_deg(elev, lat)
    max_depth = 5 # native_max_depth(elev.shape[0], base_grid)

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
        coastline_index=coastline,
        refine_workers=refine_workers,
        format_workers=format_workers,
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


# ---------------------------------------------------------------------------
# Parent-side precompute
# ---------------------------------------------------------------------------

def _precompute_airports(args, hgt_files):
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


def _precompute_coastlines(args, hgt_files):
    by_tile = {}
    if not args.osm_coastlines:
        return by_tile
    for hgt_path in hgt_files:
        if args.tile is not None:
            lat, lon = parse_tile_origin(args.tile)
            tile = args.tile
        else:
            tile, lat, lon = infer_tile_from_hgt(hgt_path)
        try:
            idx = query_osm_coastlines(lat, lon)
        except Exception as e:
            print(f"[{tile}] OSM coastline query failed: {e}")
            idx = CoastlineIndex.empty()
        by_tile[tile] = idx
    return by_tile


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _worker(args):
    (
        hgt_path, tile_override, landcover_single, landcover_dir,
        base_grid, elevation_error, slope_error,
        out_dir, scenery_name, dsftool,
        apt_dat, osm_airports, airport_flatten_radius,
        precomputed_airports,
        osm_coastlines, precomputed_coastline,
        refine_workers, format_workers,
    ) = args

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
            osm_airports=False,
            airport_flatten_radius=airport_flatten_radius,
            extra_airports=precomputed_airports,
            osm_coastlines=osm_coastlines,
            precomputed_coastlines=precomputed_coastline,
            refine_workers=refine_workers,
            format_workers=format_workers,
        )
    finally:
        catalog.close()
    return str(hgt_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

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

    parser.add_argument("--osm-coastlines", action="store_true",
                        help="Query OSM for natural=coastline and split triangles at the coast.")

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

    if args.dsftool is not None:
        dsftool_path = Path(args.dsftool)
        if not dsftool_path.is_absolute():
            dsftool_path = (Path.cwd() / dsftool_path).resolve()
        if not dsftool_path.is_file():
            parser.error(f"DSFTool binary not found: {dsftool_path}")
        args.dsftool = dsftool_path

    hgt_files = collect_hgt_inputs(args.hgt, args.hgt_dir)
    if args.tile is not None and len(hgt_files) != 1:
        parser.error("--tile can only be used when processing a single HGT file.")

    osm_by_tile = _precompute_airports(args, hgt_files)
    coast_by_tile = _precompute_coastlines(args, hgt_files)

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
            False,
            args.airport_flatten_radius,
            osm_by_tile.get(tile, []),
            args.osm_coastlines,
            coast_by_tile.get(tile),
            args.refine_jobs,
            args.format_jobs,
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
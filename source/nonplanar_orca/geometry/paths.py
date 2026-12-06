"""Polylines and polygons: resampling, raster <-> polygon, fills, spirals."""

from __future__ import annotations

import math

import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, MultiPolygon, Polygon, box

from .mesh import as_multipolygon
from .raster import Grid


def resample(points: np.ndarray, max_seg: float, closed: bool = False) -> np.ndarray:
    """Insert points so no XY segment is longer than ``max_seg``; the originals stay."""
    pts = np.asarray(points, dtype=float)
    if closed and len(pts) and not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    if len(pts) < 2:
        return pts.copy()
    seg = pts[1:] - pts[:-1]
    n = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / max_seg).astype(np.int64))
    k = np.repeat(np.arange(len(seg)), n)  # segment of each new point
    t = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + 1) / n[k]
    out = pts[k] + seg[k] * t[:, None]
    out[np.cumsum(n) - 1] = pts[1:]  # exactly the original vertices
    return np.vstack([pts[:1], out])


def flow_mm3_per_mm(width: float, height: float) -> float:
    """Orca's bead cross-section: a rectangle with semicircular sides."""
    return height * (width - height * (1.0 - math.pi / 4.0))


def mask_to_polygons(mask: np.ndarray, grid: Grid, simplify: float | None = None) -> MultiPolygon:
    """Union of the grid cells set in ``mask`` (row runs -> rectangles)."""
    rects = []
    for j in np.nonzero(mask.any(axis=1))[0]:
        d = np.diff(np.concatenate([[0], mask[j].astype(np.int8), [0]]))
        y0 = grid.y0 + j * grid.res
        for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            rects.append(box(grid.x0 + s * grid.res, y0, grid.x0 + e * grid.res, y0 + grid.res))
    if not rects:
        return MultiPolygon()
    geom = shapely.union_all(rects)
    if simplify:
        geom = geom.simplify(simplify, preserve_topology=True)
    return as_multipolygon(shapely.make_valid(geom))


def _contour_rings(F: np.ndarray, level: float) -> list[np.ndarray]:
    """Closed rings (in cell index coordinates: x = column, y = row) where the
    field ``F`` crosses ``level``: marching squares, saddles split by the cell
    centre. ``F`` must be below ``level`` along its border."""
    inside = F >= level
    ny, nx = F.shape
    # crossing points, once per edge, so neighbouring cells share them exactly
    with np.errstate(divide="ignore", invalid="ignore"):
        th = (level - F[:, :-1]) / (F[:, 1:] - F[:, :-1])  # edge (j, i)-(j, i+1)
        tv = (level - F[:-1, :]) / (F[1:, :] - F[:-1, :])  # edge (j, i)-(j+1, i)
    hx = np.arange(nx - 1)[None, :] + np.clip(np.nan_to_num(th), 0.0, 1.0)
    vy = np.arange(ny - 1)[:, None] + np.clip(np.nan_to_num(tv), 0.0, 1.0)
    v0, v1 = inside[:-1, :-1], inside[:-1, 1:]   # bottom left, bottom right
    v2, v3 = inside[1:, 1:], inside[1:, :-1]     # top right, top left
    J, I = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    # the four edges' crossing points: bottom, right, top, left
    E = [np.stack([hx[:-1, :], J], -1), np.stack([I + 1, vy[:, 1:]], -1),
         np.stack([hx[1:, :], J + 1], -1), np.stack([I, vy[:, :-1]], -1)]
    cut = [v0 != v1, v1 != v2, v2 != v3, v3 != v0]
    segs = []
    n_cut = sum(c.astype(np.int8) for c in cut)
    two = n_cut == 2
    for a in range(4):
        for b in range(a + 1, 4):
            m = two & cut[a] & cut[b]
            if m.any():
                segs.append(np.stack([E[a][m], E[b][m]], 1))
    four = n_cut == 4
    if four.any():
        centre = 0.25 * (F[:-1, :-1] + F[:-1, 1:] + F[1:, 1:] + F[1:, :-1]) >= level
        # the inside corners join through the centre when it is inside: cut off the outside corners
        off13 = four & (centre == v0)    # corners 1 and 3 cut off: (bottom, right), (top, left)
        off02 = four & ~(centre == v0)   # corners 0 and 2 cut off: (left, bottom), (right, top)
        for m, pairs in ((off13, ((0, 1), (2, 3))), (off02, ((3, 0), (1, 2)))):
            for a, b in pairs:
                if m.any():
                    segs.append(np.stack([E[a][m], E[b][m]], 1))
    if not segs:
        return []
    seg = np.concatenate(segs).astype(float)
    merged = shapely.line_merge(shapely.MultiLineString([s_ for s_ in seg if np.hypot(*(s_[1] - s_[0])) > 1e-12]))
    lines = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    return [np.asarray(ln.coords) for ln in lines if ln.is_ring and len(ln.coords) >= 4]


def _average_ring(ring: np.ndarray, step: float, window: float) -> np.ndarray:
    """A closed ring resampled every ``step`` and averaged over ``window`` along its length."""
    pts = np.asarray(ring, dtype=float)[:, :2]
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    total = float(seg.sum())
    n = int(total / step)
    k = int(round(0.5 * window / step))
    if k < 1 or n < 8 * k:  # too small to average: keep it
        return closed
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(n) * (total / n)
    even = np.column_stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])])
    c = np.vstack([np.zeros((1, 2)), np.cumsum(np.vstack([even[-k:], even, even[:k]]), axis=0)])
    avg = (c[2 * k + 1:] - c[:-2 * k - 1]) / (2 * k + 1)
    return np.vstack([avg, avg[:1]])



def level_polygons(F: np.ndarray, grid: Grid, level: float = 0.0) -> MultiPolygon:
    """Where the field ``F`` (values at the cell centres; nan counts as outside) is at least ``level``,
    as polygons whose edges run where ``F`` crosses ``level`` between the cell centres (marching
    squares): smooth wherever ``F`` is, not the cells' staircase."""
    F = np.where(np.isfinite(F), F, -np.inf)
    if not (F >= level).any():
        return MultiPolygon()
    pad = 2
    G = np.pad(np.maximum(F, level - 1.0), pad, constant_values=level - 1.0)
    geom = None
    for ring in _contour_rings(G, level):
        xy = np.column_stack([grid.x0 + (ring[:, 0] - pad + 0.5) * grid.res, grid.y0 + (ring[:, 1] - pad + 0.5) * grid.res])
        if len(xy) < 4:
            continue
        poly = shapely.make_valid(Polygon(xy))
        geom = poly if geom is None else geom.symmetric_difference(poly)  # nested rings: even-odd
    if geom is None:
        return MultiPolygon()
    return as_multipolygon(shapely.make_valid(geom).simplify(0.02 * grid.res))

def smooth_mask_outline(mask: np.ndarray, grid: Grid, sigma_cells: float = 1.5) -> MultiPolygon:
    """The cells in ``mask`` as polygons with smooth edges: the mask is blurred a
    little and its half-way line traced (marching squares). Edges lie where the
    cell outline is on average, without its staircase, so paths along them run
    straight or round instead of zigzagging by a cell (and, on a slope, bobbing
    up and down with it). Features thinner than about a cell go; corners round
    off by about ``sigma_cells`` cells.""" 
    if not mask.any():
        return MultiPolygon()
    pad = int(math.ceil(3 * sigma_cells)) + 2
    F = np.pad(mask.astype(float), pad)
    if sigma_cells > 0:
        from .raster import gaussian_smooth

        F = gaussian_smooth(F, sigma_cells, np.ones(F.shape, dtype=bool))
    F[[0, -1], :] = 0.0
    F[:, [0, -1]] = 0.0
    geom = None
    for ring in _contour_rings(F, 0.5):
        xy = np.column_stack([grid.x0 + (ring[:, 0] - pad + 0.5) * grid.res, grid.y0 + (ring[:, 1] - pad + 0.5) * grid.res])
        # what is left of single cells sticking out: averaged out along the ring (about 3 cells)
        poly = shapely.make_valid(Polygon(_average_ring(xy, 0.25 * grid.res, 6.0 * grid.res)))
        geom = poly if geom is None else geom.symmetric_difference(poly)  # nested rings: even-odd
    if geom is None:
        return MultiPolygon()
    return as_multipolygon(shapely.make_valid(geom).simplify(0.02 * grid.res))


def polygons_to_mask(geom, grid: Grid) -> np.ndarray:
    """Cells whose centre lies inside ``geom``."""
    if geom is None or geom.is_empty:
        return np.zeros(grid.shape, dtype=bool)
    X, Y = grid.centers()
    return shapely.contains_xy(geom, X, Y)


def rings_of(geom) -> list[np.ndarray]:
    """Exterior and interior rings (closed, XY) of a polygonal geometry."""
    out = []
    for p in as_multipolygon(geom).geoms:
        out.append(np.asarray(p.exterior.coords))
        out.extend(np.asarray(r.coords) for r in p.interiors)
    return out


def rectilinear_fill(geom, spacing: float, angle_deg: float, connect: bool = True,
                     max_connector: float = 2.5) -> list[np.ndarray]:
    """Parallel lines clipped to ``geom``, in boustrophedon order.

    With ``connect``, consecutive lines are joined where the connector stays
    inside the region and is at most ``max_connector`` spacings long."""
    geom = as_multipolygon(geom)
    if geom.is_empty or spacing <= 0:
        return []
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    rot = shapely.affinity.rotate(geom, -angle_deg, origin=(0, 0))  # the lines become horizontal
    minx, miny, maxx, maxy = rot.bounds
    ys = np.arange(miny + 0.5 * spacing, maxy, spacing)
    if not len(ys):
        return []
    lines = shapely.linestrings([[(minx - 1, y), (maxx + 1, y)] for y in ys])
    ordered: list[np.ndarray] = []
    flip = False
    for g in shapely.intersection(lines, rot):
        parts = []
        for s in getattr(g, "geoms", [g]):
            if isinstance(s, LineString) and not s.is_empty and s.length > 1e-6:
                c = np.asarray(s.coords)
                parts.append(c[::-1] if c[0, 0] > c[-1, 0] else c)
        if not parts:
            continue
        parts.sort(key=lambda c: c[0, 0])
        if flip:
            ordered.extend(c[::-1] for c in parts[::-1])
        else:
            ordered.extend(parts)
        flip = not flip
    if connect and ordered:
        inside = rot.buffer(1e-6)
        joined = [ordered[0]]
        for c in ordered[1:]:
            gap = LineString([joined[-1][-1], c[0]])
            if gap.length <= max_connector * spacing and inside.covers(gap):
                joined[-1] = np.vstack([joined[-1], c])
            else:
                joined.append(c)
        ordered = joined
    return [np.stack([c[:, 0] * ca - c[:, 1] * sa, c[:, 0] * sa + c[:, 1] * ca], axis=1) for c in ordered]


def concentric_rings(geom, spacing: float, first_offset: float) -> list[list[np.ndarray]]:
    """Inward offsets of ``geom``: ``rings[i]`` are the closed rings at depth
    ``first_offset + i * spacing``, outermost first."""
    out, d = [], first_offset
    while len(out) < 10000:
        g = as_multipolygon(geom.buffer(-d, join_style="mitre", mitre_limit=2.0))
        if g.is_empty or g.area < 1e-6:
            break
        out.append(rings_of(g))
        d += spacing
    return out


def spiral_fill(geom, spacing: float, first_offset: float, max_seg: float = 0.4):
    """One continuous inward spiral, for a star-shaped region with no holes.

    Each concentric ring is written in polar form ``r_i(theta)`` around the
    centroid, and the spiral blends ``r_i`` into ``r_{i+1}`` over each turn.
    Returns an (N, 2) polyline, or None when the region doesn't suit."""
    geom = as_multipolygon(geom)
    if len(geom.geoms) != 1 or len(geom.geoms[0].interiors):
        return None
    c = np.asarray(geom.geoms[0].centroid.coords[0])
    th = np.linspace(-np.pi, np.pi, 721)
    radii = []
    for rings in concentric_rings(geom, spacing, first_offset):
        if len(rings) != 1:
            break  # the offset split in two: the spiral stops here
        ring = np.asarray(rings[0])[:-1]
        rel = ring - c
        ang, rr = np.arctan2(rel[:, 1], rel[:, 0]), np.hypot(rel[:, 0], rel[:, 1])
        if np.any(rr < 1e-6) or not _star_shaped(ring, c):
            if not radii:
                return None
            break
        order = np.argsort(ang)
        a2 = np.concatenate([ang[order] - 2 * np.pi, ang[order], ang[order] + 2 * np.pi])
        radii.append(np.interp(th, a2, np.tile(rr[order], 3)))
    if len(radii) < 2:
        return None
    pts = []
    for r0, r1 in zip(radii[:-1], radii[1:]):
        n = max(32, int(np.ceil(2 * np.pi * float(r0.max()) / max_seg)))
        tt = np.linspace(0.0, 1.0, n, endpoint=False)
        ang = -np.pi + 2 * np.pi * tt
        r = (1 - tt) * np.interp(ang, th, r0) + tt * np.interp(ang, th, r1)
        pts.append(np.column_stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)]))
    n = max(32, int(np.ceil(2 * np.pi * float(radii[-1].max()) / max_seg)))
    ang = np.linspace(-np.pi, np.pi, n + 1)
    r = np.interp(ang, th, radii[-1])
    pts.append(np.column_stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)]))
    return np.vstack(pts)


def _star_shaped(ring: np.ndarray, c: np.ndarray) -> bool:
    """Every ray from ``c`` crosses the ring once: its polar angle is monotonic."""
    rel = ring - c
    ang = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    d = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi * np.sign(ang[-1] - ang[0] or 1)]]))
    return bool(np.all(d > -1e-9) or np.all(d < 1e-9))


def circularity(geom) -> float:
    """4 pi A / P^2 (1 for a circle)."""
    g = as_multipolygon(geom)
    if g.is_empty or g.length <= 0:
        return 0.0
    return float(4 * np.pi * g.area / g.length ** 2)

"""Catenary bridges: lay bridge lines along their natural sag.

A strand stretched across a gap sags into a catenary anyway. If the nozzle
pulls it straight across at the layer height, the strand is stretched and then
drops, which gives stringy, uneven bridges. Here, every bridge line segment
that crosses air between two supported anchors is laid along a catenary that
dips by ``span * sag_ratio`` (capped). The layer above gets extra flow where
the bridge dipped, so the gap under it is filled and the layer after that is
planar again.

PancakeSlicer ships the same idea ("curved bridges", sag ratio 1/80); this is
an independent implementation of the physics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString

from .geometry.raster import Grid


def unit_catenary(ratio: float, t: np.ndarray) -> np.ndarray:
    """Dip (as a fraction of span) of a catenary with sag/span = ``ratio`` at
    the parameter ``t`` in [0, 1]; 0 at both ends, ``ratio`` in the middle."""
    t = np.asarray(t, dtype=float)
    if ratio <= 0:
        return np.zeros_like(t)
    # solve a*(cosh(1/(2a)) - 1) = ratio for the catenary parameter a (span = 1)
    a = 1.0 / (8.0 * ratio)
    for _ in range(40):
        u = 0.5 / a
        f = a * (math.cosh(u) - 1.0) - ratio
        df = math.cosh(u) - 1.0 - u * math.sinh(u)
        if abs(f) < 1e-13 or df == 0:
            break
        a = max(a - f / df, 1e-4)
    return a * (math.cosh(0.5 / a) - np.cosh((t - 0.5) / a))


@dataclass
class BridgeParams:
    sag_ratio: float = 1.0 / 80.0
    min_span: float = 4.0  # mm, shorter gaps are bridged straight
    max_sag_layers: float = 0.8  # sag cap, in layer heights (the next layer fills it)
    max_segment: float = 0.5


def dip_points(p0, p1, air, layer_height: float, params: BridgeParams):
    """Points ``(x, y, dz)`` (dz <= 0) along segment p0->p1 with catenary dips
    over every air interval anchored on both sides. ``None`` if nothing dips."""
    p0 = np.asarray(p0, dtype=float)[:2]
    p1 = np.asarray(p1, dtype=float)[:2]
    seg = LineString([tuple(p0), tuple(p1)])
    L = seg.length
    if L < params.min_span or air is None or air.is_empty or not seg.intersects(air):
        return None
    inter = seg.intersection(air)
    parts = [g for g in getattr(inter, "geoms", [inter]) if isinstance(g, LineString) and g.length >= params.min_span]
    if not parts:
        return None
    d = (p1 - p0) / L
    intervals = []
    for g in parts:
        c = np.asarray(g.coords)
        s0, s1 = sorted(float(np.dot(q - p0, d)) for q in (c[0], c[-1]))
        # anchored on both sides: the air interval must not touch the segment ends
        if s0 <= 1e-6 or s1 >= L - 1e-6:
            continue
        intervals.append((s0, s1))
    if not intervals:
        return None
    max_sag = params.max_sag_layers * layer_height
    ss = [0.0, L]
    for s0, s1 in intervals:
        n = max(2, int(math.ceil((s1 - s0) / params.max_segment)))
        ss.extend(np.linspace(s0, s1, n + 1).tolist())
    ss = np.unique(np.round(np.array(ss), 9))
    dz = np.zeros(len(ss))
    for s0, s1 in intervals:
        span = s1 - s0
        ratio = min(params.sag_ratio, max_sag / span)
        m = (ss >= s0) & (ss <= s1)
        dz[m] = -span * unit_catenary(ratio, (ss[m] - s0) / span)
    xy = p0 + np.outer(ss, d)
    return np.column_stack([xy, dz])


@dataclass
class DipMap:
    """Raster of how deep the bridge below dipped (mm, >= 0)."""

    grid: Grid
    depth: np.ndarray = field(default=None)

    def __post_init__(self):
        if self.depth is None:
            self.depth = np.zeros(self.grid.shape)

    @staticmethod
    def around(bounds, res=0.5) -> "DipMap":
        x0, y0, x1, y1 = bounds
        return DipMap(Grid.around(x0, y0, x1, y1, res, pad=2.0))

    def add(self, pts: np.ndarray, width: float) -> None:
        """Stamp a dipped polyline (x, y, dz) with the bead width."""
        g = self.grid
        r = max(1, int(math.ceil(0.5 * width / g.res)))
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            depth = -min(a[2], b[2])
            if depth <= 0:
                continue
            n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / g.res)))
            for t in np.linspace(0, 1, n + 1):
                x = a[0] + (b[0] - a[0]) * t
                y = a[1] + (b[1] - a[1]) * t
                dd = -(a[2] + (b[2] - a[2]) * t)
                i, j = g.cell_of(x, y)
                i0, i1 = max(0, int(i) - r), min(g.nx, int(i) + r + 1)
                j0, j1 = max(0, int(j) - r), min(g.ny, int(j) + r + 1)
                blk = self.depth[j0:j1, i0:i1]
                np.maximum(blk, dd, out=blk)

    def sample(self, x, y) -> np.ndarray:
        g = self.grid
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        inside = (x >= g.x0) & (x < g.x0 + g.nx * g.res) & (y >= g.y0) & (y < g.y0 + g.ny * g.res)
        i, j = g.cell_of(x, y)
        return np.where(inside, self.depth[j, i], 0.0)

    @property
    def any(self) -> bool:
        return bool(np.any(self.depth > 0))

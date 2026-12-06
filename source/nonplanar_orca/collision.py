"""Print-head collision check against a height map of already-printed material.

For a nozzle tip at ``p = (x, y, z)`` and material height map ``M``, the head
collides when some head box with underside ``h`` (relative to the tip) has
material under its footprint higher than ``z + h - margin``.

With ``U(d)`` the head underside height at horizontal offset ``d``, the test
``max_d M(p + d) - U(d) > z`` is evaluated for every tip at once through a
"clearance map" ``D(p) = max_b [RectMax_b(M)(p) - h_b]`` (one rectangular max
filter per box), so checking many points costs a few full-grid passes.

Material inside the nozzle allowance cylinder (``r <= allowance_radius``,
``z <= tip + allowance_height``) never counts: the nozzle face is supposed to
ride on the bead it is laying.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .head import HeadEnvelope
from .geometry.raster import Grid, max_filter_1d, max_filter_rect


@dataclass
class CollisionReport:
    colliding: np.ndarray  # bool per checked point
    depth: np.ndarray  # how far (mm) material intrudes into the head, <=0 = clear
    worst_box: list[str]

    @property
    def any(self) -> bool:
        return bool(np.any(self.colliding))

    @property
    def count(self) -> int:
        return int(np.count_nonzero(self.colliding))


class ClearanceMap:
    """Precomputed ``D`` for one material height map."""

    def __init__(self, head: HeadEnvelope, M: np.ndarray, grid: Grid, extra_margin: float = 0.0,
                 nozzle_tolerance: float = 0.0, min_tip_z: float | None = None):
        """``nozzle_tolerance``: extra height allowed under the nozzle's own
        boxes. A cell holds the highest material in it, so on a slope the
        material next to the tip reads up to half a cell's rise too high.
        ``min_tip_z``: the lowest tip that will be checked. Boxes whose
        underside is then above all the material can't collide and are
        skipped (exact; a measured head has a box every 3 % of height)."""
        self.head = head
        self.grid = grid
        self.M = M
        res = grid.res
        lm = head.lateral_margin
        fill = -np.inf
        D = np.full(M.shape, fill)
        W = np.full(M.shape, -1, dtype=np.int64)
        boxes = head.boxes
        ar, ah = head.allowance_radius, head.allowance_height
        # merge boxes that quantize to the same cell footprint: keep min threshold
        quantized: dict[tuple[int, int, int, int, bool, bool], tuple[float, int]] = {}
        for k, b in enumerate(boxes):
            lo_x, lo_y = b.min[0] - lm, b.min[1] - lm
            hi_x, hi_y = b.max[0] + lm, b.max[1] + lm
            thr = b.min[2] - (0.0 if b.nozzle else head.margin) - extra_margin
            if b.nozzle and not getattr(b, "block", False):  # the nozzle cone, not the hotend body
                thr += nozzle_tolerance
            corners = [(lo_x, lo_y), (lo_x, hi_y), (hi_x, lo_y), (hi_x, hi_y)]
            if max(math.hypot(cx, cy) for cx, cy in corners) <= ar + 1e-9:
                thr = max(thr, ah)  # fully inside the allowance cylinder
            key = (
                int(math.floor(lo_x / res)),
                int(math.ceil(hi_x / res)),
                int(math.floor(lo_y / res)),
                int(math.ceil(hi_y / res)),
                b.infinite_x,
                b.infinite_y,
            )
            if key not in quantized or thr < quantized[key][0]:
                quantized[key] = (thr, k)
        finite = np.isfinite(M)
        Mf = np.where(finite, M, fill)
        top = float(Mf.max()) if Mf.size else -np.inf
        if min_tip_z is not None and np.isfinite(top):
            quantized = {k: v for k, v in quantized.items() if v[0] < top - min_tip_z + 1e-6}
        rowmax = Mf.max(axis=1)  # for infinite-X boxes
        colmax = Mf.max(axis=0)  # for infinite-Y boxes
        for (ilo, ihi, jlo, jhi, inf_x, inf_y), (thr, k) in quantized.items():
            if inf_x and inf_y:
                val = np.full(M.shape, Mf.max() if Mf.size else fill)
            elif inf_x:
                r = max_filter_1d(rowmax, jlo, jhi, axis=0, fill=fill)
                val = np.broadcast_to(r[:, None], M.shape)
            elif inf_y:
                c = max_filter_1d(colmax, ilo, ihi, axis=0, fill=fill)
                val = np.broadcast_to(c[None, :], M.shape)
            else:
                val = max_filter_rect(Mf, ilo, ihi, jlo, jhi, fill=fill)
            cand = val - thr
            better = cand > D
            D = np.where(better, cand, D)
            W = np.where(better, k, W)
        self.D = D
        self.W = W

    def check(self, points: np.ndarray) -> CollisionReport:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        i, j = self.grid.cell_of(pts[:, 0], pts[:, 1])
        d = self.D[j, i] - pts[:, 2]
        hit = d > 1e-6
        names = sorted({self.head.boxes[w].name for w in self.W[j, i][hit] if w >= 0})
        return CollisionReport(hit, d, names)


def material_grid(xmin, ymin, xmax, ymax, head: HeadEnvelope, res: float = 0.5) -> Grid:
    """Grid covering a region plus the head's reach (material out there matters)."""
    pad = min(head.reach(), 120.0)
    return Grid.around(xmin, ymin, xmax, ymax, res, pad=pad)


def check_field_layers(mesh, fld, layer_phis, head: HeadEnvelope, res: float = 1.0, max_checks: int = 24,
                       max_points: int = 6000, active_from: float = 0.0):
    """Head-collision scan for field-sliced (slant / conical / segment) prints.

    For a sample of layers, the material printed so far is approximated from
    the part's top/bottom height maps and the layer surface ``z(x, y, phi)``
    (layers are monotonic, so everything below the surface is done), and the
    head is tested at points of the current layer. Returns a list of
    ``(phi, colliding_points, box_names)`` for layers with collisions.
    """
    from .geometry.raster import rasterize

    phis = [float(p) for p in layer_phis if p >= active_from]
    if not phis:
        return []
    step = max(1, int(np.ceil(len(phis) / max_checks)))
    sample = phis[::step]
    if phis[-1] not in sample:
        sample.append(phis[-1])
    lo, hi = mesh.bounds
    grid = material_grid(lo[0], lo[1], hi[0], hi[1], head, res)
    Ht, _ = rasterize(mesh, grid, "top")
    Hb, _ = rasterize(mesh, grid, "bottom")
    foot = np.isfinite(Ht)
    X, Y = grid.centers()
    xs, ys = X[foot], Y[foot]
    ht, hb = Ht[foot], Hb[foot]
    out = []
    for phi in sample:
        S = np.asarray(fld.z_of(xs, ys, np.full(xs.shape, phi)), dtype=float)
        S = _cap_at_unreached_cuts(fld, xs, ys, S, phi)
        has = S >= hb
        M = np.full(grid.shape, -np.inf)
        M[foot] = np.where(has, np.minimum(S, ht), -np.inf)
        on_layer = has & (S <= ht + 1e-6)
        idx = np.nonzero(on_layer)[0]
        if not len(idx):
            continue
        if len(idx) > max_points:  # spread evenly (numpy.random would import `secrets`: a file prompt in Orca)
            idx = idx[np.unique(np.linspace(0, len(idx) - 1, max_points).round().astype(np.int64))]
        pts = np.column_stack([xs[idx], ys[idx], S[idx]])
        # the layer surface tilts; a cell holds its highest point, so next to
        # the tip the layer itself reads up to half a cell diagonal x its slope
        # too high (seen: "nozzle" warnings on conical layers that printed fine)
        gx, gy, gz = (np.asarray(g, dtype=float) for g in fld.grad(xs[idx], ys[idx], S[idx]))
        slope = float(np.nanmax(np.hypot(gx, gy) / np.maximum(np.abs(gz), 1e-6))) if len(idx) else 0.0
        tol = 0.5 * np.sqrt(2.0) * res * min(slope, 1.8) + 0.05
        rep = ClearanceMap(head, M, grid, nozzle_tolerance=tol, min_tip_z=float(pts[:, 2].min())).check(pts)
        if rep.any:
            out.append((phi, rep.count, rep.worst_box))
    return out


def _cap_at_unreached_cuts(fld, xs, ys, S, phi):
    """Where a segment's own layers haven't reached yet (its layers run at
    another angle than its cut plane), the material printed there stops at its
    cut plane, not at the parent's layer surface."""
    from .planes import SegmentField

    if not isinstance(fld, SegmentField) or not fld.segments:
        return S
    own = fld.membership(xs, ys, S)
    layer = fld.owner_of_layer(xs, ys, np.full(xs.shape, phi))
    S = S.copy()
    for k, seg in enumerate(fld.segments):
        m = (own == k) & (layer != k)
        if m.any():
            nx, ny, nz = seg.normal
            ox, oy, oz = seg.origin
            S[m] = oz - (nx * (xs[m] - ox) + ny * (ys[m] - oy)) / nz
    return S

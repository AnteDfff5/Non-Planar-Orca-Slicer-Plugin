"""Orca's regions (parts with their filaments, modifiers, painted colours) in non-planar layers.

Each point of a layer-space outline takes the region that held it in Orca's
own flat slices at the point's real height (to about 0.3 mm)."""

from __future__ import annotations

import math

import numpy as np
import shapely

from .geometry.mesh import as_multipolygon
from .geometry.paths import mask_to_polygons
from .geometry.raster import Grid


def split_by_regions(geom, phi: float, fld, snap: list, tops, nreg: int, res: float = 0.3) -> list:
    """Split a non-planar layer outline (sliced at ``phi``) into Orca's regions:
    each point takes the region that held it in Orca's own flat slices at the
    point's real height. Returns one geometry (or None) per region."""
    out: list = [None] * nreg
    if geom.is_empty:
        return out
    x0, y0, x1, y1 = geom.bounds
    # quick path: the flat layers this one passes through all hold one and the same
    # region (a colour change elsewhere, a part that ends below): no grid needed
    cg = Grid.around(x0, y0, x1, y1, max(2.0, res), pad=0.0)
    CX, CY = cg.centers()
    cz = np.asarray(fld.z_of(CX.ravel(), CY.ravel(), np.full(CX.size, float(phi))), dtype=float)
    lo_i = int(np.clip(np.searchsorted(tops, cz.min() - 1.0, side="left"), 0, len(tops) - 1))
    hi_i = int(np.clip(np.searchsorted(tops, cz.max() + 1.0, side="left"), 0, len(tops) - 1))
    used = {k for li in range(lo_i, hi_i + 1) for k, g in enumerate(snap[li][:nreg]) if g is not None}
    if len(used) == 1:
        out[used.pop()] = geom
        return out
    # at most about 150 000 cells a layer (a 200 mm part: 0.5 mm cells)
    res = max(res, math.sqrt(max((x1 - x0) * (y1 - y0), 0.0) / 150000.0))
    grid = Grid.around(x0, y0, x1, y1, res, pad=res)
    X, Y = grid.centers()
    inside = shapely.contains_xy(geom, X, Y)
    lab = np.full(grid.shape, -2, dtype=np.int64)  # -2 outside, -1 inside without a region yet
    lab[inside] = -1
    xs, ys = X[inside], Y[inside]
    if len(xs):
        z = np.asarray(fld.z_of(xs, ys, np.full(len(xs), float(phi))), dtype=float)
        L = np.clip(np.searchsorted(tops, z, side="left"), 0, len(tops) - 1)
        got = np.full(len(xs), -1, dtype=np.int64)
        for li in np.unique(L):
            sel = np.nonzero(L == li)[0]
            for r, g in enumerate(snap[li][:nreg]):
                if g is None or not len(sel):
                    continue
                hit = shapely.contains_xy(g, xs[sel], ys[sel])
                got[sel[hit]] = r
                sel = sel[~hit]
        lab[inside] = got
    found = lab[lab >= 0]
    if not len(found):  # nothing to go by: everything to the first region in use
        first = next((r for r, g in enumerate(snap[0]) if g is not None), 0)
        out[min(first, nreg - 1)] = geom
        return out
    # cells between regions (the layer reaches where Orca's flat slice didn't): nearest region
    for _ in range(int(4.0 / res)):
        todo = lab == -1
        if not todo.any():
            break
        P = np.pad(lab, 1, constant_values=-2)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb = P[1 + dy:1 + dy + lab.shape[0], 1 + dx:1 + dx + lab.shape[1]]
            fill = todo & (nb >= 0)
            lab = np.where(fill, nb, lab)
            todo &= ~fill
    dominant = int(np.bincount(found).argmax())
    lab[lab == -1] = dominant
    present = np.unique(lab[lab >= 0])
    if len(present) == 1:
        out[int(present[0])] = geom
        return out
    # cells just outside the outline take their neighbour's region, so each region's
    # cells cover the band along the outline (cells stop up to half a cell short of
    # it) and the boundaries between regions stay where the cells put them
    for _ in range(2):
        out_cells = lab == -2
        P = np.pad(lab, 1, constant_values=-2)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nb = P[1 + dy:1 + dy + lab.shape[0], 1 + dx:1 + dx + lab.shape[1]]
            fill = out_cells & (nb >= 0)
            lab = np.where(fill, nb, lab)
            out_cells &= ~fill
    # the largest region is the outline minus the others: only the smaller ones are
    # built from cells (simplified staircases: boundaries stay within a cell)
    counts = {int(r): int((lab == r).sum()) for r in present.tolist()}
    order = sorted(counts, key=lambda r: -counts[r])
    big = order[0]
    taken = None
    polys = {}
    for r in order[1:]:
        poly = shapely.make_valid(mask_to_polygons(lab == r, grid, simplify=0.5 * res))
        polys[r] = poly
        g = poly.intersection(geom)
        if taken is not None:
            g = g.difference(taken)
        if not g.is_empty:
            out[r] = g
            taken = g if taken is None else taken.union(g)
    rest = geom if taken is None else geom.difference(taken)
    out[big] = rest if not rest.is_empty else None
    # snapped to 0.1 micron: pieces that touch stay valid once Orca rounds them to its scaled integers
    return [None if g is None or g.is_empty else as_multipolygon(shapely.set_precision(g, 1e-4)) for g in out]

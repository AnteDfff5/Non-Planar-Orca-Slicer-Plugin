"""Let Orca plan supports for the part's real shape.

Orca plans supports from each layer's outline (``lslices``), comparing it with
the layer below: what is not held up by the layer below is an overhang. The
plugin's layers are layer-space slices (see :mod:`.fields`), and in that view
the part has overhangs it doesn't have: where a cut plane starts a tilted
segment, the segment's first layer floats over a gap that is solid in the real
part, and Orca supports the gap (tree branches routed around the part to reach
it, holding nothing up in the print). Tilted layers also make some faces look
flatter or steeper than they are.

For the support step only, each layer gets a *support view* instead: its own
outline plus everything above it that, in the real part, does not need
support, carried down layer by layer::

    S(top) = layer(top)
    S(L)   = layer(L) + (S(L+1) - O(L+1))

``O(L)`` is the part of layer L's real material that sits on a surface needing
support in real space (:class:`.support.SupportNeed`: Orca's threshold angle,
against the real layers). Whatever Orca then finds unsupported in ``S(L+1)``
over ``S(L)`` lies inside ``O(L+1)``: supports go only where the real part
needs them. The filled-in area stands in for material the real part has there
(the gap under a cut segment is solid), so Orca's trees route around it as
they would around the part.

The plugin sets these outlines just before Orca's support step (after
ironing) and puts the layer outlines back right after it (see
``adapter._support_view_in`` / ``_support_view_out``). Supports are still
printed in the tilted layers, as before; only where Orca puts them changes.
"""

from __future__ import annotations

import math

import numpy as np
import shapely

from .geometry.raster import Grid
from .geometry.paths import mask_to_polygons


def real_overhang(geom, phi: float, fld, need, layer_height: float, res: float = 0.5):
    """The part of layer outline ``geom`` (layer value ``phi``) whose real material
    sits on a surface that needs support: within about two layers above it."""
    if geom is None or geom.is_empty:
        return None
    x0, y0, x1, y1 = geom.bounds
    res = max(res, math.sqrt(max((x1 - x0) * (y1 - y0), 0.0) / 200000.0))
    grid = Grid.around(x0, y0, x1, y1, res, pad=res)
    X, Y = grid.centers()
    inside = shapely.contains_xy(geom, X, Y)
    if not inside.any():
        return None
    xs, ys = X[inside], Y[inside]
    zs = np.asarray(fld.z_of(xs, ys, np.full(xs.shape, float(phi))), dtype=float)
    hit = np.asarray(need.touch(xs, ys, zs, below=0.1, above=2.0 * layer_height), dtype=bool)
    if not hit.any():
        return None
    mask = np.zeros(X.shape, dtype=bool)
    mask[inside] = hit
    # a cell is a whole square: grow by half a cell so partly covered edge cells count
    return mask_to_polygons(mask, grid).buffer(0.5 * res, join_style="mitre")


def support_view(geoms: list, phis: list[float], fld, need, layer_height: float, res: float = 0.5) -> list:
    """Per layer (bottom-up, as ``geoms``): the outline Orca's support step should see."""
    out: list = [None] * len(geoms)
    carry = None
    for k in range(len(geoms) - 1, -1, -1):
        g = geoms[k]
        if g is not None and g.is_empty:
            g = None
        if carry is not None and not carry.is_empty:
            s = carry if g is None else shapely.union(g, carry)
        else:
            s = g
        out[k] = s
        if s is None:
            carry = None
            continue
        over = real_overhang(g, phis[k], fld, need, layer_height, res) if g is not None else None
        nxt = s if over is None or over.is_empty else s.difference(over)
        # keep the carried area simple: it is only ever compared with the layers below
        carry = shapely.set_precision(nxt.simplify(0.05), 1e-3) if not nxt.is_empty else None
    return out


def overhangs(view: list, width: float = 0.45) -> list:
    """What Orca's support step would see as unsupported in each layer of ``view``
    (a layer over the one below it, grown by half a line): for tests and checks."""
    out = [None]
    for below, layer in zip(view[:-1], view[1:]):
        if layer is None or layer.is_empty:
            out.append(None)
            continue
        if below is None or below.is_empty:
            out.append(layer)
            continue
        d = layer.difference(below.buffer(0.5 * width))
        out.append(None if d.is_empty else d)
    return out


# ------------------------------------------------------------- flat supports
class _FlatLayers:
    """The base layers of a segment field as a field: flat, at ``base_z(phi)``."""

    def __init__(self, fld):
        self.fld = fld

    def z_of(self, x, y, phi, **_):
        x, phi = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(phi, dtype=float))
        return np.asarray(self.fld.base_z(phi), dtype=float) + 0.0 * x


def flat_late_share(fld, need, gap: float) -> float:
    """Supports print in the flat base layers (layer phi at ``base_z(phi)``): can they
    be ready in time? Every surface that needs support must be printed no earlier
    than the flat layer under it. Where a tilted segment's layers reach such a
    surface first (its layers run ahead of the flat ones there: a plane that rises
    towards the overhang), they can't. Returns the share of needing surface
    printed too early for flat supports (0 = flat supports work)."""
    S = getattr(need, "samples", None)
    if S is None or not len(S):
        return 0.0
    x, y, z = S[:, 0], S[:, 1], S[:, 2] + 0.05  # the material just above the surface
    own = np.asarray(fld.membership(x, y, z))
    if not (own >= 0).any():
        return 0.0
    phi = np.asarray(fld.phi(x, y, z), dtype=float)
    base = np.asarray(fld.base_phi(S[:, 2] - gap), dtype=float)
    late = (own >= 0) & (phi < base - 1e-6)
    return float(np.mean(late))


def flat_view(fld, mesh, phis: list[float], need, layer_height: float, res: float = 0.5) -> list:
    """The support view for flat supports: the real part cut flat at each base
    layer's height, with what needs no support (with the tilted layers) carried down."""
    from .geometry.mesh import MeshSlicer

    slicer = MeshSlicer(mesh)
    geoms = []
    for phi in phis:
        g = slicer.slice(float(fld.base_z(phi)))
        geoms.append(None if g is None or g.is_empty else g)
    return support_view(geoms, phis, _FlatLayers(fld), need, layer_height, res)


def real_view(mesh, phis: list[float]) -> list:
    """The part as Orca slices it without the plugin: the real mesh cut at each
    layer's own slicing height. Orca then plans exactly the supports it would plan
    without cut planes (same trees, same normal supports); the rewrite re-slices
    them into the plugin's layers."""
    from .geometry.mesh import MeshSlicer

    slicer = MeshSlicer(mesh)
    out = []
    for phi in phis:
        g = slicer.slice(float(phi))
        out.append(None if g is None or g.is_empty else g)
    return out


def flat_lead(fld, mesh) -> float:
    """How much taller (mm) flat supports can stand than a tilted segment printing
    beside them: its cut face's height range (the flat layers reach the face's top
    when the segment's layers start at its bottom)."""
    from .planes import cut_face

    lead = 0.0
    for seg in getattr(fld, "segments", []):
        sec = cut_face(mesh, seg)
        if sec is None or sec.is_empty:
            continue
        xy = shapely.get_coordinates(sec.boundary)
        if not len(xy):
            continue
        zs = seg.plane_z(xy[:, 0], xy[:, 1])
        lead = max(lead, float(zs.max() - zs.min()))
    return lead

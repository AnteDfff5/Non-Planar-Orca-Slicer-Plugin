"""Supports of field-mode objects in the G-code.

Orca plans supports in layer space. Mapped through tilted layers, some of it
lands inside the part, under the bed, in a cut plane's gap (it would pile up
on the plane) or holds nothing up: those pieces are left out
(:meth:`GcodeRewriter.planned_drop`). This module adds:

* :func:`idle_structures`: whole support structures (a tree, a column,
  followed layer to layer) that never touch a surface needing support;
* :func:`reslice`: tree supports planned on the part's real shape. Where the
  plugin's layers are flat, each prints Orca's own lines from the flat layer at
  its height; where they tilt, the trees are sliced again as a volume (Orca's
  areas per flat layer, stacked) and each tilted layer prints the walls of its
  cut through it. (Taking Orca's lines at each spot cut round walls into arcs;
  putting whole branch sections into one tilted layer left slanted slits in
  leaning branches.) Interface roofs are rebuilt as areas and filled densely;
* :func:`columns`: a column under any support that would still start in the
  air (flat under the plane, from what is below up to one layer under it);
* :func:`in_air`: how much support prints with nothing under it.
"""

from __future__ import annotations

import math

import numpy as np
import shapely

from ..geometry.mesh import as_multipolygon
from ..geometry.paths import flow_mm3_per_mm, mask_to_polygons, rectilinear_fill, resample
from ..geometry.raster import Grid, binary_dilate, binary_erode, label_components, uf_find
from ..toolpaths import Shell, ShellPath
from .motion import NB_X, NB_Y
from .scan import cumlen

MIN_PIECE = 1.0  # support pieces shorter than this (mm) between left-out stretches go too
AIR_WARN = 5.0  # warn when this much support (mm) prints with nothing under it
COLUMN_GAP = 0.2  # a column on the part keeps this gap (Orca's default bottom distance)
COLUMN_SPACING = 1.5  # fill spacing in a column
COLUMN_MAX_SPEED = 150.0  # mm/s
CLOSE_CELLS = 3  # roofs: gaps closed between interface lines
JOIN = 0.6  # re-sliced pieces closer than this are one line
MIN_RESLICED = 0.4  # re-sliced lines shorter than this are left out
SECTION_SPREAD = 3.0  # the tilted surface rises at most this much across one section (else tiles)
FLAT_SLOPE = 0.02  # a layer flatter than this keeps Orca's support lines; steeper ones slice the volume
VOLUME_RES = 0.25  # cell size (mm) of the re-sliced tree volume
VOLUME_MAX_CELLS = 250_000  # per flat layer (the cells grow on a large plate)


def drop_short_runs(drop: np.ndarray, pts: np.ndarray, min_len: float) -> np.ndarray:
    """``drop`` with every run of kept points shorter than ``min_len`` (XY) dropped too."""
    out = np.asarray(drop, dtype=bool).copy()
    keep = ~out
    if not keep.any():
        return out
    cl = cumlen(pts)
    d = np.diff(np.concatenate([[0], keep.astype(np.int8), [0]]))
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        if cl[b - 1] - cl[a] < min_len - 1e-9:
            out[a:b] = True
    return out


# ------------------------------------------------------------ structures
def _zc(m):
    """A support move's heights as Orca planned them (what the checks and the re-slice use)."""
    zc = getattr(m, "zc", None)
    return m.z if zc is None else zc


def idle_structures(rw) -> set:
    """Move indices of support whose whole structure never touches a surface
    that needs support (trees beside a cut-plane part, grown up to the plane,
    kept only because a real overhang nearby needed support)."""
    if not any(o.support_touch is not None for o in rw.transforms):
        return set()
    groups: dict = {}
    for k in rw.extrusions.tolist():
        a = rw.ann[int(rw.mv.line[k])]
        o = rw.tf(a.obj)
        m = rw.pre.get(k)
        if o is None or o.support_touch is None or not a.support or m is None:
            continue
        off = o.offsets.get(a.obj[2], (0.0, 0.0))
        groups.setdefault((id(o), a.obj[2]), (o, []))[1].append(
            (k, a.layer, m.pts[:, 0] - off[0], m.pts[:, 1] - off[1], _zc(m) - o.z_shift))
    idle, res = set(), 0.5
    for o, mv in groups.values():
        X = np.concatenate([q[2] for q in mv])
        Y = np.concatenate([q[3] for q in mv])
        x0, y0 = float(X.min()) - 2 * res, float(Y.min()) - 2 * res
        nx, ny = int(np.ceil((X.max() - x0) / res)) + 3, int(np.ceil((Y.max() - y0) / res)) + 3
        by_layer: dict[int, list] = {}
        for i, q in enumerate(mv):
            by_layer.setdefault(q[1], []).append(i)
        parent: list[int] = []

        def find(a):
            return uf_find(parent, a)

        node_of, touch, prev = [0] * len(mv), [], None
        for L in sorted(by_layer):
            ks = by_layer[L]
            lens = np.array([len(mv[i][2]) for i in ks])
            XS, YS, ZS = (np.concatenate([mv[i][j] for i in ks]) for j in (2, 3, 4))
            IX, IY = np.floor((XS - x0) / res).astype(int), np.floor((YS - y0) / res).astype(int)
            mask = np.zeros((ny, nx), dtype=bool)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    mask[np.clip(IY + dy, 0, ny - 1), np.clip(IX + dx, 0, nx - 1)] = True
            lab, n = label_components(mask)
            base = len(parent)
            parent.extend(range(base, base + n + 1))
            first = np.cumsum(lens) - lens
            for i, c in zip(ks, lab[IY[first], IX[first]].tolist()):
                node_of[i] = base + int(c)
            tl = np.zeros(n + 1, dtype=bool)
            np.logical_or.at(tl, lab[IY, IX], np.asarray(o.support_touch(XS, YS, ZS), dtype=bool))
            touch.extend(tl.tolist())
            if prev is not None:  # structures go on from the layer below where they overlap
                plab, pbase = prev
                both = (plab > 0) & (lab > 0)
                for a_, b_ in (np.unique(np.stack([plab[both], lab[both]], axis=1), axis=0).tolist() if both.any() else []):
                    ra, rb = find(pbase + a_), find(base + b_)
                    if ra != rb:
                        parent[max(ra, rb)] = min(ra, rb)
            prev = (lab, base)
        useful = {find(node) for node, t in enumerate(touch) if t}
        idle.update(q[0] for i, q in enumerate(mv) if find(node_of[i]) not in useful)
    return idle


# -------------------------------------------------------- object's layers
def _object_moves(rw, o):
    """The object's extrusions (first copy) with their mapped points, its
    layers (label Z -> the G-code Z Orca prints it at, also for layers with
    only labels), and its support line width, layer height and speed."""
    ext = set(rw.extrusions.tolist())
    copy0, moves, widths, heights, feeds = None, [], [], [], []
    role_feeds: dict = {}  # Orca's speed for each kind of support (an interface is slower)
    layer_g, label_g, shift, feed = {}, {}, [], None
    rw.layer_no = {}
    kol = rw.k_of_line
    for li, a in enumerate(rw.ann):
        if a.obj is None or rw.tf(a.obj) is not o:
            continue
        k = kol.get(li)
        if a.support and k is not None and "F" in rw.mv.words[k]:
            feed = rw.mv.words[k]["F"]
        if copy0 is None:
            copy0 = a.obj[2]
        if a.obj[2] != copy0:
            continue
        key = round(a.layer_z, 3)
        rw.layer_no.setdefault(key, a.layer)
        m = rw.pre.get(k) if k is not None and k in ext else None
        if m is None:
            label_g.setdefault(key, a.layer_z)
            continue
        if key not in layer_g:
            layer_g[key] = m.phi0  # the G-code Z of the layer's moves (Orca's layer value)
            shift.append(m.phi0 - a.layer_z)
        moves.append((k, a, m, a.support))
        if a.support:
            widths.append(a.width)
            heights.append(a.height)
            if feed:
                feeds.append(feed)
                role = "Support interface" if "interface" in a.feature.lower() else "Support"
                role_feeds.setdefault(role, []).append(feed)
    dz = float(np.median(shift)) if shift else 0.0
    for key, v in label_g.items():
        layer_g.setdefault(key, v + dz)
    w = float(np.median(widths)) if widths else 0.42
    hs = [h for h in heights if h > 0]
    lh = float(np.median(hs)) if hs else 0.2
    speed = min(float(np.median(feeds)) / 60.0 if feeds else rw.s.top_speed, COLUMN_MAX_SPEED)
    rw.support_speeds = {r: min(float(np.median(f)) / 60.0, COLUMN_MAX_SPEED) for r, f in role_feeds.items()}
    off = o.offsets.get(copy0, (0.0, 0.0)) if copy0 is not None else (0.0, 0.0)
    return off, moves, layer_g, w, lh, speed


def _spaced_layers(layer_g: dict, lh: float) -> list:
    """(key, G-code Z, step from the last) of the layers support goes in, about
    a layer height apart (Orca's own support layers can sit between the object's)."""
    out, last = [], -math.inf
    for key in sorted(layer_g):
        pg = layer_g[key]
        if pg - last >= 0.9 * lh:
            out.append((key, pg, pg - last if math.isfinite(last) else lh))
            last = pg
    return out


def _cells_ok(o, xs, ys, zr, h) -> np.ndarray:
    """Where a support bead at ``zr`` (``h`` thick) may go: not in the part or
    within 0.6 mm of it, with a gap over it."""
    ok = np.ones(len(xs), dtype=bool)
    if o.inside is None:
        return ok
    for dx, dy in ((0.0, 0.0), (0.6, 0.0), (-0.6, 0.0), (0.0, 0.6), (0.0, -0.6)):
        ok &= ~np.asarray(o.inside(xs + dx, ys + dy, zr - o.z_shift), dtype=bool)
    return ok & ~np.asarray(o.inside(xs, ys, zr - h - COLUMN_GAP - o.z_shift), dtype=bool)


def _solid_region(mask, grid):
    """The cells ``mask`` as smooth polygons with their holes filled."""
    region = mask_to_polygons(mask, grid)
    region = shapely.union_all([shapely.Polygon(g.exterior) for g in as_multipolygon(region).geoms])
    return region.simplify(0.6 * grid.res).buffer(0)


def _layer_shells(o, grid, mask, dense, pg: float, w: float, h: float, speed: float, angle: float) -> list:
    """Support toolpaths for the cells ``mask`` in the layer at G-code Z ``pg``:
    a perimeter and a sparse fill (dense in ``dense``)."""
    region = _solid_region(mask, grid)
    if region.is_empty:
        return []
    dense_g = mask_to_polygons(dense, grid) if dense is not None and dense.any() else None
    loops, sparse, tight = [], [], []
    for poly in as_multipolygon(region.buffer(-0.5 * w)).geoms:
        for ring in [poly.exterior, *poly.interiors]:
            loops.append((np.asarray(ring.coords)[:, :2], "perimeter", True))
    inner = region.buffer(-0.9 * w)
    parts = ((inner.intersection(dense_g) if dense_g is not None else None, w, tight),
             (inner.difference(dense_g) if dense_g is not None else inner, COLUMN_SPACING, sparse))
    for part, spacing, into in parts:
        if part is not None and not part.is_empty:
            into.extend((np.asarray(ln)[:, :2], "fill", False) for ln in rectilinear_fill(part, spacing, angle))
    shells = []
    for paths, role in ((loops + sparse, "Support"), (tight, "Support interface")):
        sp = []
        for xy, kind, closed in paths:
            if len(xy) >= 2:
                q = resample(xy, 0.5)
                zq = np.asarray(o.z_of(q[:, 0], q[:, 1], np.full(len(q), pg)), dtype=float) - o.z_shift
                sp.append(ShellPath(np.column_stack([q, zq]), np.ones(len(q) - 1), kind, closed))
        if sp:
            shells.append(Shell(-1, 0, -1, w, h, flow_mm3_per_mm(w, h), sp, role=role, speed=speed))
    return shells


def _dz_dphi(o, xs, ys, pg: float) -> tuple[np.ndarray, np.ndarray]:
    phi = np.full(len(xs), pg)
    zr = np.asarray(o.z_of(xs, ys, phi), dtype=float)
    return zr, (zr - np.asarray(o.z_of(xs, ys, phi - 0.05), dtype=float)) / 0.05


def _reached(o, xs, ys, zr, pg: float) -> np.ndarray:
    """The layer ``pg`` really reaches these points (not a cut plane's gap)."""
    return np.abs(np.asarray(o.phi_of(xs, ys, zr), dtype=float) - pg) < 0.02


# ---------------------------------------------------------------- columns
def columns(rw) -> None:
    if not rw.s.support_columns:
        return
    for o in rw.transforms:
        if o.z_of is None or o.phi_of is None or (o.support_flat and not o.support_reslice) or o.support_interleave:
            continue
        try:
            n = _columns_for(rw, o)
        except Exception as exc:  # never lose the export over the columns
            rw.warnings.append(f"object {o.name!r}: support columns skipped ({type(exc).__name__}: {exc})")
            continue
        if n:
            rw.bump("support_column_layers", n)


def _columns_for(rw, o) -> int:
    off, moves, layer_g, w, lh, speed = _object_moves(rw, o)
    rows = []
    for k, a, m, sup in moves:
        drop = rw.planned_drop(k) if sup else None
        keep = np.ones(len(m.pts), dtype=bool) if drop is None else ~drop
        if keep.any():
            rows.append((a.layer, m.pts[keep, 0] - off[0], m.pts[keep, 1] - off[1], m.z[keep], sup))
    for key, shells in o.shells_after_z.items():  # what the plugin prints itself (re-sliced trees)
        for sh in shells:
            if sh.is_support and key in rw.layer_no:
                for path in sh.paths:
                    q = path.points
                    rows.append((rw.layer_no[key], q[:, 0], q[:, 1], q[:, 2] + o.z_shift, True))
    if not any(r[4] for r in rows):
        return 0
    L, X, Y, Z, S = _stack(rows)
    floor = rw.s.z_offset
    air = air_mask(L, X, Y, Z, S, floor)
    if not air.any():
        return 0
    res = 0.5
    grid = Grid.around(float(X[air].min()), float(Y[air].min()), float(X[air].max()), float(Y[air].max()), res, pad=2.0)
    ci, cj = grid.cell_of(X[air], Y[air])
    need = np.full(grid.shape, np.inf)  # the lowest support in the air per cell: where its column must reach
    np.minimum.at(need, (cj, ci), Z[air])
    nd = need.copy()  # a cell wider all round
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            nd = np.minimum(nd, np.roll(np.roll(need, dj, axis=0), di, axis=1))
    cand = np.isfinite(nd)
    # what each column stands on: support or the bed, or the part (with a gap)
    ing = (X >= grid.x0) & (X < grid.x0 + grid.nx * res) & (Y >= grid.y0) & (Y < grid.y0 + grid.ny * res)
    gi, gj = grid.cell_of(X[ing], Y[ing])
    zz, ss = Z[ing], S[ing]
    under = zz < nd[gj, gi] - 0.05
    top_sup, top_part = np.full(grid.shape, -np.inf), np.full(grid.shape, -np.inf)
    np.maximum.at(top_sup, (gj[under & ss], gi[under & ss]), zz[under & ss])
    np.maximum.at(top_part, (gj[under & ~ss], gi[under & ~ss]), zz[under & ~ss])
    z_from = np.maximum(np.maximum(top_sup, top_part + COLUMN_GAP), floor)
    Xc, Yc = grid.centers()
    xs, ys, nd_c, zf_c = Xc[cand], Yc[cand], nd[cand], z_from[cand]
    made = 0
    for key, pg, step in _spaced_layers(layer_g, lh):
        zr, dzdp = _dz_dphi(o, xs, ys, pg)
        h = np.clip(dzdp * step, 0.05, 1.0)
        col = _reached(o, xs, ys, zr, pg) & (zr - h >= zf_c - 0.05) & (zr <= nd_c - h + 0.1)
        if col.any():
            col &= _cells_ok(o, xs, ys, zr, h)
        if not col.any():
            continue
        mask, top = np.zeros(grid.shape, dtype=bool), np.zeros(grid.shape, dtype=bool)
        mask[cand] = col
        top[cand] = col & (nd_c - zr < 3.0 * h)  # its last layers under the support: dense
        shells = _layer_shells(o, grid, mask, top, pg, w, float(np.median(h[col])), speed, 45.0 if made % 2 == 0 else 135.0)
        for sh in shells:
            sh.kind = "support column under support that would start in the air"
        if shells:
            o.shells_after_z.setdefault(key, []).extend(shells)
            made += 1
    return made


# ---------------------------------------------------------------- reslice
def reslice(rw) -> None:
    for o in rw.transforms:
        if not o.support_reslice or o.z_of is None or o.phi_of is None or o.support_z_of is None:
            continue
        if o.support_interleave:
            try:
                n = _interleave_for(rw, o)
            except Exception as exc:  # never lose the export over it
                rw.warnings.append(f"object {o.name!r}: supports left out ({type(exc).__name__}: {exc})")
                continue
            if n:
                rw.bump("support_interleaved", n)
            continue
        try:
            n = _reslice_for(rw, o)
        except Exception as exc:  # never lose the export over it
            rw.warnings.append(f"object {o.name!r}: tree supports above the cut planes left out "
                               f"({type(exc).__name__}: {exc})")
            continue
        if n:
            rw.bump("support_resliced_layers", n)


def _interleave_for(rw, o) -> int:
    """Supports planned by Orca on the part's real shape, printed flat at the heights
    Orca planned them (its own lines), each piece just before the first of the
    plugin's layers that reaches its height over it: under the cut planes with
    the flat layers, above them between the tilted layers. A piece of support
    goes no later than the support above it. Returns how many pieces."""
    off, moves, layer_g, w, lh, speed = _object_moves(rw, o)
    # the layers that print the part decide when support is due; Orca's layers holding only support
    # (normal supports at their own heights) are where support between two of them goes
    part_keys = {round(a.layer_z, 3) for k, a, m, sup in moves if not sup}
    layers = _spaced_layers({k: v for k, v in layer_g.items() if k in part_keys}, lh) or _spaced_layers(layer_g, lh)
    if not layers:
        return 0
    keys = [q[0] for q in layers]
    pgs = np.array([q[1] for q in layers])
    all_keys = sorted(layer_g)
    runs = []  # (flat height, annotation, points (object frame XY))
    for k, a, m, sup in moves:
        if not sup or k in rw.sup_idle or m.ins is None:
            continue
        keep = ~m.ins & ~m.idle  # every support move is taken out of Orca's place and printed here
        if not keep.any():
            continue
        P = m.pts - np.asarray(off)
        zc = round(float(_zc(m)[0]), 4)
        d = np.diff(np.r_[0, keep.astype(np.int8), 0])
        for r0, r1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if r1 - r0 >= 2 and float(np.hypot(*np.diff(P[r0:r1], axis=0).T).sum()) >= MIN_RESLICED:
                runs.append((zc, a, P[r0:r1], rw.tool_at(k)))
    if not runs:
        return 0
    allp = np.vstack([r[2] for r in runs])
    res = max(0.5, math.sqrt((np.ptp(allp[:, 0]) + 4) * (np.ptp(allp[:, 1]) + 4) / VOLUME_MAX_CELLS))
    grid = Grid.around(float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max()),
                       res, pad=2.0)
    zs = sorted({r[0] for r in runs})
    by_z: dict[float, list[int]] = {}
    for i, r in enumerate(runs):
        by_z.setdefault(r[0], []).append(i)
    # the flat layers (under the planes) and their heights: while they print, support up to the bottom of the
    # slope goes in with the flat layer at its height even where a plane passes lower (the owner's L: trees
    # beyond the low end of the plane waited for the tilted layers and then a few layers printed dozens of
    # support heights at once); above it, it waits for the tilted layers, or it would stand taller than the
    # part beside the nozzle when they start
    Xc, Yc = grid.centers()
    probe_x = np.array([grid.x0, grid.x0 + grid.nx * grid.res, grid.x0, grid.x0 + 0.5 * grid.nx * grid.res])
    probe_y = np.array([grid.y0, grid.y0, grid.y0 + grid.ny * grid.res, grid.y0 + 0.5 * grid.ny * grid.res])
    hz = np.array([np.asarray(o.z_of(probe_x, probe_y, np.full(4, pg)), dtype=float) for pg in pgs])
    flat_j = np.ptp(hz, axis=1) < 1e-3
    flat_idx = np.nonzero(flat_j)[0]
    flat_h = hz[flat_idx, 0]
    # the bottom of the slope: the lowest part material the tilted layers print
    z_low = math.inf
    if o.inside is not None and len(flat_idx) and not flat_j.all():
        pp = np.vstack([m.pts - np.asarray(off) for k, a, m, sup in moves if not sup] or [allp])
        pgrid = Grid.around(float(pp[:, 0].min()), float(pp[:, 1].min()), float(pp[:, 0].max()), float(pp[:, 1].max()),
                            max(1.0, math.sqrt((np.ptp(pp[:, 0]) + 1) * (np.ptp(pp[:, 1]) + 1) / 20000.0)))
        gx, gy = (c.ravel() for c in pgrid.centers())
        for zz in np.arange(0.3, max(zs) + 0.5, 0.2):
            ins = np.asarray(o.inside(gx, gy, np.full(len(gx), zz) - o.z_shift), dtype=bool)
            if not ins.any():
                continue
            own = np.searchsorted(pgs, np.asarray(o.phi_of(gx[ins], gy[ins], np.full(int(ins.sum()), zz)), dtype=float) - 0.02)
            if (~flat_j[np.minimum(own, len(pgs) - 1)]).any():
                z_low = float(zz)
                break
    # where the part has tilted material in a cell's column (the lowest of it): support over it waits for it
    lowest_tilted = np.full(grid.shape, np.inf)
    if o.inside is not None and len(flat_idx) and not flat_j.all():
        zmax = max(zs)
        probe = np.arange(0.3, zmax, 0.4)
        cx, cy = Xc.ravel(), Yc.ravel()
        for zz in probe:
            zz_v = np.full(len(cx), zz)
            ins = np.asarray(o.inside(cx, cy, zz_v - o.z_shift), dtype=bool)
            if not ins.any():
                continue
            own = np.searchsorted(pgs, np.asarray(o.phi_of(cx[ins], cy[ins], zz_v[ins]), dtype=float) - 0.02)
            tilted = ~flat_j[np.minimum(own, len(pgs) - 1)]
            hit = np.zeros(len(cx), dtype=bool)
            hit[np.nonzero(ins)[0][tilted]] = True
            lt = lowest_tilted.ravel()
            lt[hit] = np.minimum(lt[hit], zz)
            lowest_tilted = lt.reshape(grid.shape)
    # islands: support within 1 mm in one flat layer; each goes in as one piece
    isl = np.zeros(len(runs), dtype=np.int64)
    lab_of: dict[float, np.ndarray] = {}
    first: list[int] = []  # per island: the first layer reaching its height over it
    base = 0
    for z in zs:
        idx = by_z[z]
        m = np.zeros(grid.shape, dtype=bool)
        pts = [resample(runs[i][2], 0.5 * res) for i in idx]
        for q in pts:
            ci, cj = grid.cell_of(q[:, 0], q[:, 1])
            m[cj, ci] = True
        lab, n = label_components(binary_dilate(m, max(1, int(round(1.0 / res)))))
        lab_of[z] = np.where(lab > 0, lab + base, 0)
        for i, q in zip(idx, pts):
            ci, cj = grid.cell_of(q[:1, 0], q[:1, 1])
            isl[i] = base + int(lab[cj[0], ci[0]])
        # the layer passing through (x, y, z) has the value phi(x, y, z): the first of ours at or above it
        cells = np.nonzero(lab)
        ph = np.asarray(o.phi_of(Xc[cells], Yc[cells], np.full(len(cells[0]), z)), dtype=float)
        jj = np.searchsorted(pgs, ph - 0.02)
        lj = lab[cells]
        fj = np.full(n + 1, len(pgs), dtype=np.int64)
        np.minimum.at(fj, lj, jj)
        f = np.searchsorted(flat_h, z - 0.01)  # the first flat layer at or above this height
        if f < len(flat_idx) and z <= z_low:
            waits = np.zeros(n + 1, dtype=bool)  # tilted part under it: it waits for that
            np.logical_or.at(waits, lj, lowest_tilted[cells] < z)
            fj = np.where(waits, fj, np.minimum(fj, flat_idx[f]))
        first.extend(fj[1:].tolist())
        base += n
    first = np.array([0] + first, dtype=np.int64)  # island ids start at 1
    # no piece after the support resting on it: pull pieces earlier, top down
    for z_lo, z_hi in zip(zs[-2::-1], zs[:0:-1]):
        lo, hi = lab_of[z_lo], binary_dilate(lab_of[z_hi] > 0, 1)
        hi_lab = lab_of[z_hi]
        both = (lo > 0) & hi
        if not both.any():
            continue
        # every island above that touches it, through the dilated cells
        near = np.where(hi_lab > 0, hi_lab, 0)
        for dj, di in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(np.roll(near, dj, axis=0), di, axis=1)
            c = (lo > 0) & (sh > 0)
            if c.any():
                np.minimum.at(first, lo[c], first[sh[c]])
    def slot_for(j: int, z: float) -> float:
        """The layer it goes after: of the layers before the one that reaches it (back to the part layer
        before that), the last whose own height is not above the support's (Orca's support-only layer at
        that height, so no layer is left empty: an empty one reset Orca's move slider to 0)"""
        if j >= len(keys):
            return all_keys[-1]
        tgt = keys[j]
        lo = keys[j - 1] if j > 0 else -math.inf
        cands = [k for k in all_keys if lo <= k < tgt] or [keys[max(j - 1, 0)]]
        fit = [k for k in cands if layer_g[k] <= z + 0.01]
        return fit[-1] if fit else cands[0]

    # the filament: Orca prints one filament per section of a layer (a PETG interface in its own section);
    # a piece goes into a section of its filament, the latest one in time and not before the support under it
    tool_keys = rw.tool_layers(o)
    pos = {k: i for i, k in enumerate(all_keys)}
    isl_tool: dict[int, int | None] = {}
    for i, r in enumerate(runs):
        isl_tool.setdefault(int(isl[i]), r[3])
    slot_of: dict[int, float] = {}
    changes: dict = {}  # filament -> layers where the plugin adds a filament change for pieces in it
    for zi, z in enumerate(zs):
        cur = lab_of[z]
        below = lab_of[zs[zi - 1]] if zi > 0 else None
        for I in np.unique(cur[cur > 0]).tolist():
            due = slot_for(int(first[I]), z)
            t = isl_tool.get(I)
            lo_i = -1
            if below is not None:
                under = np.unique(below[binary_dilate(cur == I, 1) & (below > 0)])
                lo_i = max((pos[slot_of[int(u)]] for u in under.tolist() if int(u) in slot_of), default=-1)
            pick = due
            if len(tool_keys) > 1 and t is not None and due not in tool_keys.get(t, ()):
                ok = [k for k in all_keys[max(lo_i, 0):pos[due] + 1] if k in tool_keys.get(t, ())]
                if ok:
                    pick = ok[-1]
                else:  # no section of its filament in time: a filament change of the plugin's (never late);
                    # with the other pieces of that change where they can be, so there are few changes
                    near = [k for k in changes.get(t, ()) if max(lo_i, 0) <= pos[k] <= pos[due]]
                    pick = max(near, key=pos.get) if near else due
                    changes.setdefault(t, set()).add(pick)
            slot_of[I] = pick

    out: dict[tuple, list] = {}
    for i, (z, a, P, t) in enumerate(runs):
        slot = slot_of.get(int(isl[i])) or slot_for(int(first[isl[i]]), z)
        role = "Support interface" if "interface" in a.feature.lower() else "Support"
        key = (slot, z, role, round(float(a.width or w), 3), round(float(a.height or lh), 3), t)
        q = resample(P, 0.5)
        out.setdefault(key, []).append(ShellPath(np.column_stack([q, np.full(len(q), z - o.z_shift)]),
                                                 np.ones(len(q) - 1), "fill", False))
    for (slot, z, role, ww, hh, t) in sorted(out, key=lambda q: q[:5]):
        o.shells_after_z.setdefault(slot, []).append(
            Shell(-1, 0, -1, ww, hh, flow_mm3_per_mm(ww, hh), out[(slot, z, role, ww, hh, t)], role=role,
                  speed=getattr(rw, "support_speeds", {}).get(role, speed),
                  kind="support printed flat, before the plugin's layers reach it",
                  tool=t if len(tool_keys) > 1 else None))
    return len(out)


class _SupportTop:
    """The highest support Orca planned at each spot (0.5 mm cells, each the
    highest of itself and its neighbours): re-sliced support never goes above it."""

    def __init__(self, lines: list, res: float = 0.5):
        self.res, self.h = res, None
        if not lines:
            return
        P = np.vstack([q[0] for q in lines])
        Z = np.concatenate([np.full(len(q[0]), q[1]) for q in lines])
        self.x0, self.y0 = float(P[:, 0].min()) - 2 * res, float(P[:, 1].min()) - 2 * res
        ix, iy = np.floor((P[:, 0] - self.x0) / res).astype(np.int64), np.floor((P[:, 1] - self.y0) / res).astype(np.int64)
        h = np.full((int(ix.max()) + 3, int(iy.max()) + 3), -np.inf)
        np.maximum.at(h, (ix, iy), Z)
        g = h.copy()
        for dx, dy in zip(NB_X, NB_Y):
            g = np.maximum(g, np.roll(np.roll(h, dx, axis=0), dy, axis=1))
        self.h = g

    def at(self, x, y) -> np.ndarray:
        out = np.full(np.shape(x), -np.inf)
        if self.h is None:
            return out
        ix = np.floor((np.asarray(x) - self.x0) / self.res).astype(np.int64)
        iy = np.floor((np.asarray(y) - self.y0) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.h.shape[0]) & (iy >= 0) & (iy < self.h.shape[1])
        out[ok] = self.h[ix[ok], iy[ok]]
        return out


def _reslice_for(rw, o) -> int:
    off, moves, layer_g, w, lh, speed = _object_moves(rw, o)
    layers = _spaced_layers(layer_g, lh)
    if not layers:
        return 0
    keys = [q[0] for q in layers]
    pgs, steps = np.array([q[1] for q in layers]), np.array([q[2] for q in layers])
    flat_z = sorted({round(float(_zc(m)[0]), 4) for k, a, m, sup in moves if sup})
    if not flat_z:
        return 0
    zk = np.array(flat_z)
    top = _SupportTop([(m.pts - np.asarray(off), float(_zc(m)[0])) for k, a, m, sup in moves if sup])
    pieces: dict[int, list] = {}  # tilted layer -> support line pieces (object frame XY)
    roof: list = []  # interface left out above the planes: (flat layer, points)
    vol: list = []  # the rest: (flat layer, polyline) -> the volume the tilted layers cut
    XS, YS, KS, MV = [], [], [], []
    for k, a, m, sup in moves:
        if not sup or k in rw.sup_idle or m.ins is None:
            continue
        redo = m.bad & ~m.ins & ~m.idle  # left out above a plane: printed again in the tilted layers
        if not redo.any():
            continue
        P = m.pts - np.asarray(off)
        j = int(np.searchsorted(zk, round(float(_zc(m)[0]), 4) - 1e-6))
        if "interface" in a.feature.lower():
            roof.append((j, P[redo]))
            continue
        d = np.diff(np.r_[0, redo.astype(np.int8), 0])
        for r0, r1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            vol.append((j, P[r0:r1]))
        XS.append(np.where(redo, P[:, 0], np.nan))  # left-out neighbours split the line
        YS.append(P[:, 1])
        KS.append(np.full(len(P), j))
        MV.append(np.full(len(P), len(MV)))
    if XS:
        _sections(o, XS, YS, KS, MV, zk, pgs, pieces, top)
    used = set()
    if vol:
        used |= _volume(o, vol, zk, layers, w, speed)
    for j in sorted(pieces):
        paths = [q for q in _chain(pieces[j], JOIN) if float(np.hypot(*np.diff(q, axis=0).T).sum()) >= MIN_RESLICED]
        if not paths:
            continue
        pg, sp, hs = float(pgs[j]), [], []
        for q in paths:
            q = resample(q, 0.5)
            zq, dzdp = _dz_dphi(o, q[:, 0], q[:, 1], pg)
            hs.append(dzdp * steps[j])
            sp.append(ShellPath(np.column_stack([q, zq - o.z_shift]), np.ones(len(q) - 1), "perimeter", False))
        h = float(np.clip(np.median(np.concatenate(hs)), 0.05, 1.0))
        o.shells_after_z.setdefault(keys[j], []).append(
            Shell(-1, 0, -1, w, h, flow_mm3_per_mm(w, h), sp, role="Support", speed=speed,
                  kind="tree support re-sliced into this tilted layer"))
        used.add(keys[j])
    made = len(used)
    if roof:
        made += _roof(o, roof, zk, layers, w, speed)
    return made


def _sections(o, XS, YS, KS, MV, zk, pgs, pieces: dict, top: _SupportTop) -> None:
    """Which tilted layer prints which of Orca's flat support lines: each section
    (a branch: support within 1 mm in one flat layer; a wide area in tiles)
    goes whole into the tilted layer whose surface passes through its flat
    layer at its middle. A section mostly printed already in that layer is
    left out. Never above the highest support Orca planned there, never in the part."""
    X, Y, K, M = (np.concatenate(v) for v in (XS, YS, KS, MV))
    K = K.astype(np.int64)
    live = np.isfinite(X)
    X = np.where(live, X, 0.0)
    res = 0.5
    grid = Grid.around(float(X[live].min()), float(Y[live].min()), float(X[live].max()), float(Y[live].max()), res, pad=2.0)
    ci, cj = grid.cell_of(X, Y)
    wide = max(4.0, SECTION_SPREAD / max(o.layer_slope, 1e-3))
    tile = 0.7 * wide
    sec = np.full(len(X), -1, dtype=np.int64)
    nsec = 0
    for kk in np.unique(K[live]):
        idx = np.nonzero(live & (K == kk))[0]
        m = np.zeros(grid.shape, dtype=bool)
        m[cj[idx], ci[idx]] = True
        lab, n = label_components(binary_dilate(m, 2))
        lp = lab[cj[idx], ci[idx]]
        for c in range(1, n + 1):
            q = idx[lp == c]
            if not len(q):
                continue
            if max(np.ptp(X[q]), np.ptp(Y[q])) > wide:
                _, t = np.unique(np.stack([np.floor(X[q] / tile), np.floor(Y[q] / tile)], axis=1).astype(np.int64),
                                 axis=0, return_inverse=True)
                sec[q] = nsec + t.ravel()
                nsec += int(t.max()) + 1
            else:
                sec[q] = nsec
                nsec += 1
    if nsec == 0:
        return
    ok = sec >= 0
    cnt = np.bincount(sec[ok], minlength=nsec).astype(float)
    cx = np.bincount(sec[ok], weights=X[ok], minlength=nsec) / np.maximum(cnt, 1)
    cy = np.bincount(sec[ok], weights=Y[ok], minlength=nsec) / np.maximum(cnt, 1)
    ck = np.zeros(nsec, dtype=np.int64)
    ck[sec[ok]] = K[ok]
    zhi = zk[ck]
    zlo = np.where(ck > 0, zk[np.maximum(ck - 1, 0)], zk[ck] - (zk[1] - zk[0] if len(zk) > 1 else 0.3))
    order = np.argsort(sec, kind="stable")
    order = order[sec[order] >= 0]
    bounds = np.searchsorted(sec[order], np.arange(nsec + 1))
    for j, pg in enumerate(pgs):
        zc = np.asarray(o.z_of(cx, cy, np.full(nsec, pg)), dtype=float)
        take = np.nonzero((zc > zlo) & (zc <= zhi))[0]
        if not len(take):
            continue
        take = take[np.argsort(np.abs(zc[take] - 0.5 * (zlo[take] + zhi[take])))]  # nearest its flat layer's middle
        used = np.zeros(grid.shape, dtype=bool)
        for c in take.tolist():
            pts = order[bounds[c]:bounds[c + 1]]
            if not len(pts) or used[cj[pts], ci[pts]].mean() > 0.5:
                continue
            used[cj[pts], ci[pts]] = True
            ph = np.full(len(pts), pg)
            zt = np.asarray(o.z_of(X[pts], Y[pts], ph), dtype=float)
            tilt = _reached(o, X[pts], Y[pts], zt, pg)
            tilt &= _slope(o, X[pts], Y[pts], pg) < FLAT_SLOPE  # tilted spots: the volume (_volume)
            tilt &= zt <= top.at(X[pts], Y[pts]) + 0.05
            if o.inside is not None:
                tilt &= ~np.asarray(o.inside(X[pts], Y[pts], zt - o.z_shift), dtype=bool)
            brk = np.nonzero((np.diff(M[pts]) != 0) | (np.diff(pts) != 1) | (tilt[1:] != tilt[:-1]))[0] + 1
            for seg in np.split(np.arange(len(pts)), brk):
                if len(seg) >= 2 and tilt[seg[0]]:
                    q = pts[seg]
                    pieces.setdefault(j, []).append(np.column_stack([X[q], Y[q]]))


def _slope(o, xs, ys, pg: float, e: float = 0.3) -> np.ndarray:
    """How steep the layer ``pg`` is at these points (rise per mm)."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    ph = np.full(len(xs), pg)

    def z(dx, dy):
        return np.asarray(o.z_of(xs + dx, ys + dy, ph), dtype=float)

    return np.hypot(z(e, 0.0) - z(-e, 0.0), z(0.0, e) - z(0.0, -e)) / (2 * e)


def _volume(o, vol: list, zk, layers: list, w: float, speed: float) -> set:
    """Tree supports where the plugin's layers tilt: Orca's support area in each
    flat layer (its lines, closed and filled: branches are rings), stacked into a
    volume; each tilted layer prints the walls of its cut through it. Returns the
    layers that got some."""
    allp = np.vstack([q[1] for q in vol])
    x0, y0 = allp.min(axis=0)
    x1, y1 = allp.max(axis=0)
    res = max(VOLUME_RES, math.sqrt((x1 - x0 + 4) * (y1 - y0 + 4) / VOLUME_MAX_CELLS))
    grid = Grid.around(float(x0), float(y0), float(x1), float(y1), res, pad=2.0)
    nk, ncell = len(zk), grid.nx * grid.ny
    by_k: dict[int, list] = {}
    for j, P in vol:
        by_k.setdefault(j, []).append(resample(P, 0.4 * res) if len(P) >= 2 else P)
    packed = np.zeros((nk, (ncell + 7) // 8), dtype=np.uint8)  # the volume, a bit per cell and flat layer
    anyv = np.zeros(grid.shape, dtype=bool)
    lo = np.full(grid.shape, nk, dtype=np.int64)
    hi = np.full(grid.shape, -1, dtype=np.int64)
    for j, runs in by_k.items():
        P = np.vstack(runs)
        ci, cj = grid.cell_of(P[:, 0], P[:, 1])
        m = np.zeros(grid.shape, dtype=bool)
        m[cj, ci] = True
        m = binary_erode(fill_holes(binary_dilate(m, 1)), 1) | m
        packed[j] = np.packbits(m.ravel())
        anyv |= m
        lo[m] = np.minimum(lo[m], j)
        hi[m] = np.maximum(hi[m], j)
    jj, ii = np.nonzero(anyv)
    flat_i = jj * grid.nx + ii
    Xc, Yc = grid.centers()
    xs, ys = Xc[anyv], Yc[anyv]
    zlo = zk[lo[anyv]] - 0.5
    zhi = zk[hi[anyv]]
    used = set()
    for key, pg, step in layers:
        zr, dzdp = _dz_dphi(o, xs, ys, pg)
        cand = (zr > zlo) & (zr <= zhi)
        if not cand.any():
            continue
        c = np.nonzero(cand)[0]
        c = c[_reached(o, xs[c], ys[c], zr[c], pg) & (_slope(o, xs[c], ys[c], pg) >= FLAT_SLOPE)]
        if not len(c):
            continue
        k = np.minimum(np.searchsorted(zk, zr[c] - 1e-6), nk - 1)  # the flat layer at this height
        bit = (packed[k, flat_i[c] >> 3] >> (7 - (flat_i[c] & 7))) & 1
        c = c[bit.astype(bool)]
        if not len(c):
            continue
        h = np.clip(dzdp[c] * step, 0.05, 1.0)
        c = c[_cells_ok(o, xs[c], ys[c], zr[c], h)]
        if not len(c):
            continue
        mask = np.zeros(grid.shape, dtype=bool)
        mask[jj[c], ii[c]] = True
        hh = float(np.median(np.clip(dzdp[c] * step, 0.05, 1.0)))
        sh = _wall_shells(o, grid, mask, pg, w, hh, speed)
        if sh is not None:
            o.shells_after_z.setdefault(key, []).append(sh)
            used.add(key)
    return used


def _wall_shells(o, grid, mask, pg: float, w: float, h: float, speed: float):
    """The walls of a tree's cut (``mask``) in the layer at G-code Z ``pg``, as
    Orca prints its branches: a ring, two on the larger ones, hollow inside."""
    region = _solid_region(mask, grid)
    if region.is_empty:
        return None
    sp = []
    for poly in as_multipolygon(region).geoms:
        rings = [poly.buffer(0.5 * grid.res - 0.5 * w)]
        inner = poly.buffer(0.5 * grid.res - 1.5 * w)
        if not inner.is_empty and inner.area > 4.0:
            rings.append(inner)
        for ring_area in rings:
            for g in as_multipolygon(ring_area).geoms:
                for ring in [g.exterior, *g.interiors]:
                    xy = np.asarray(ring.coords)[:, :2]
                    if len(xy) < 3 or float(np.hypot(*np.diff(xy, axis=0).T).sum()) < MIN_RESLICED:
                        continue
                    q = resample(xy, 0.5)
                    zq = np.asarray(o.z_of(q[:, 0], q[:, 1], np.full(len(q), pg)), dtype=float) - o.z_shift
                    sp.append(ShellPath(np.column_stack([q, zq]), np.ones(len(q) - 1), "perimeter", True))
    if not sp:
        return None
    return Shell(-1, 0, -1, w, h, flow_mm3_per_mm(w, h), sp, role="Support", speed=speed,
                 kind="tree support re-sliced into this tilted layer")


def _roof(o, roof: list, zk, layers: list, w: float, speed: float) -> int:
    """Interface above the cut planes: its area per flat layer, sliced again
    with the tilted layers and filled densely."""
    allp = np.vstack([q[1] for q in roof])
    res = 0.5
    grid = Grid.around(float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max()),
                       res, pad=3.0)
    V = np.zeros((len(zk), *grid.shape), dtype=bool)
    for j, P in roof:
        ci, cj = grid.cell_of(P[:, 0], P[:, 1])
        V[j, cj, ci] = True
    for j in range(len(zk)):
        if V[j].any():
            V[j] = fill_holes(binary_erode(binary_dilate(V[j], CLOSE_CELLS), CLOSE_CELLS))
    anyv = V.any(axis=0)
    jj, ii = np.nonzero(anyv)
    Xc, Yc = grid.centers()
    xs, ys = Xc[anyv], Yc[anyv]
    made = 0
    for key, pg, step in layers:
        zr, dzdp = _dz_dphi(o, xs, ys, pg)
        tilted = _reached(o, xs, ys, zr, pg)
        if not tilted.any():
            continue
        k = np.searchsorted(zk, zr - 1e-6)
        hit = tilted & (k < len(zk)) & V[np.minimum(k, len(zk) - 1), jj, ii]
        if not hit.any():
            continue
        h = np.clip(dzdp * step, 0.05, 1.0)
        hit &= _cells_ok(o, xs, ys, zr, h)
        if not hit.any():
            continue
        mask = np.zeros(grid.shape, dtype=bool)
        mask[anyv] = hit
        shells = _layer_shells(o, grid, mask, mask, pg, w, float(np.median(h[hit])), speed, 45.0 if made % 2 == 0 else 135.0)
        for sh in shells:
            sh.kind = "support interface re-sliced into this tilted layer"
        if shells:
            o.shells_after_z.setdefault(key, []).extend(shells)
            made += 1
    return made


def _chain(pieces: list, join: float) -> list:
    """Polylines joined where one ends less than ``join`` mm from where the next
    starts (or ends: reversed)."""
    out: list = []
    for p in pieces:
        p = np.asarray(p, dtype=float)
        if len(p) < 2:
            continue
        if out:
            end = out[-1][-1]
            if float(np.hypot(*(p[0] - end))) <= join:
                out[-1] = np.vstack([out[-1], p])
                continue
            if float(np.hypot(*(p[-1] - end))) <= join:
                out[-1] = np.vstack([out[-1], p[::-1]])
                continue
        out.append(p)
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """``mask`` with every hole (an empty area not reaching the edge) filled."""
    lab, n = label_components(~mask)
    if n == 0:
        return mask
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return mask | ((lab > 0) & ~np.isin(lab, edge))


# ------------------------------------------------------------------ in air
def _stack(rows):
    L = np.concatenate([np.full(len(r[1]), r[0], dtype=np.int64) for r in rows])
    X = np.concatenate([r[1] for r in rows])
    Y = np.concatenate([r[2] for r in rows])
    Z = np.concatenate([np.broadcast_to(np.asarray(r[3], dtype=float), np.shape(r[1])) for r in rows])
    S = np.concatenate([np.full(len(r[1]), bool(r[4])) for r in rows])
    return L, X, Y, Z, S


def air_mask(L, X, Y, Z, S, floor_z: float, res: float = 0.5, window: float = 1.0) -> np.ndarray:
    """Per point: support (``S``) more than ``window`` above the floor with
    nothing from an earlier layer within ``window`` under it (3 x 3 cells)."""
    air = np.zeros(len(Z), dtype=bool)
    check = S & (Z > floor_z + window)
    if not check.any():
        return air
    ix, iy = np.floor(X / res).astype(np.int64), np.floor(Y / res).astype(np.int64)
    ix -= ix.min() - 1
    iy -= iy.min() - 1
    H = np.full((int(ix.max()) + 2, int(iy.max()) + 2), -np.inf)
    order = np.argsort(L, kind="stable")
    for blk in np.split(order, np.nonzero(np.diff(L[order]))[0] + 1):
        c = blk[check[blk]]
        if len(c):
            below = np.max(H[ix[c][None, :] + NB_X[:, None], iy[c][None, :] + NB_Y[:, None]], axis=0)
            air[c] = below < Z[c] - window
        np.maximum.at(H, (ix[blk], iy[blk]), Z[blk])
    return air


def in_air(printed: list, floor_z: float) -> tuple[int, float | None]:
    """(support points printed with nothing under them, the lowest one's height)."""
    L, X, Y, Z, S = _stack(printed)
    air = air_mask(L, X, Y, Z, S, floor_z)
    if not air.any():
        return 0, None
    return int(air.sum()), float(Z[air].min())

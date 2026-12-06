"""Planar objects with extras: curved-bottom clipping, waves, catenary bridges.

Each handler gets one of Orca's moves and returns replacement lines, or None
to leave the move to the normal handling."""

from __future__ import annotations

import math

import numpy as np
import shapely

from .motion import hold, simplify
from .scan import Ann, move_points, rebuild

_NO_CLIP = ("support", "brim", "skirt", "prime", "wipe")


def planar_move(rw, k: int, o, a: Ann, line: str) -> list[str] | None:
    if o.clip_by_z:
        res = clip(rw, k, o, a)
        if res is not None:
            return res
    if o.bridge_params is not None:
        res = bridges(rw, k, o, a)
        if res is not None:
            return res
    if o.wave is not None:
        return waves(rw, k, o, a)
    return None


def _xy_extrusion(rw, k: int, level: bool = True) -> bool:
    """A move that extrudes and changes XY (and, with ``level``, stays at its layer's Z)."""
    st, mv = rw.st, rw.mv
    s, e = mv.start[k], mv.end[k]
    return (mv.de[k] > 0 and (abs(e[0] - s[0]) > 1e-9 or abs(e[1] - s[1]) > 1e-9)
            and not (level and "Z" in mv.words[k] and abs(e[2] - st.cmd_z) > 1e-9))


def clip(rw, k: int, o, a: Ann) -> list[str] | None:
    """Leave out the part of a planar extrusion inside a curved-bottom band."""
    st, s, mv = rw.st, rw.s, rw.mv
    area = o.clip_by_z.get(round(a.layer_z, 3))
    if area is None or mv.arc[k] or any(t in a.feature.lower() for t in _NO_CLIP):
        return None
    if st.real_z is not None or not _xy_extrusion(rw, k, level=False):  # (Z contouring moves too)
        return None
    off = o.offsets.get(a.obj[2])
    if off is None:
        return None
    w, tgt, de = mv.words[k], mv.end[k], float(mv.de[k])
    p0, p1 = np.array([st.x - off[0], st.y - off[1]]), np.array([tgt[0] - off[0], tgt[1] - off[1]])
    seg = shapely.LineString([tuple(p0), tuple(p1)])
    if not seg.intersects(area):
        return None
    cuts = []
    inter = seg.intersection(area)
    for g in getattr(inter, "geoms", [inter]):
        if isinstance(g, shapely.LineString) and g.length > 1e-6:
            cuts.append(tuple(sorted((seg.project(shapely.Point(g.coords[0])), seg.project(shapely.Point(g.coords[-1]))))))
    if not cuts:
        return None
    L = seg.length
    stops, kinds, cur = [0.0], [], 0.0
    for a0, a1 in sorted(cuts):
        if a0 > cur + 1e-6:
            stops.append(a0)
            kinds.append("out")
        stops.append(a1)
        kinds.append("in")
        cur = a1
    if cur < L - 1e-6:
        stops.append(L)
        kinds.append("out")
    out, feed, d = [], w.get("F"), (p1 - p0) / max(L, 1e-12)
    can_retract = s.retract_length > 0 or s.firmware_retract
    for (sa, sb), kind in zip(zip(stops[:-1], stops[1:]), kinds):
        q = p0 + d * sb
        gx, gy, share = q[0] + off[0], q[1] + off[1], (sb - sa) / max(L, 1e-12)
        if kind == "out":
            out.append(rebuild("G1", gx, gy, None, st.emit_e(de * share, de * share), feed))
            continue
        # no plastic here: a travel, over finished shells if needed
        ps = p0 + d * sa
        safe = rw.obstacle_height(ps[0] + off[0], ps[1] + off[1], gx, gy, st.cmd_z)
        long_gap = (sb - sa) > 1.0 and can_retract
        if long_gap:
            out.append(rw._retract())
        if safe is not None:
            out.append(rw._zmove(safe))
        out.append(rebuild("G1", gx, gy, None, st.emit_e(0.0, de * share) if not st.relative_e else None, None))
        if safe is not None:
            out.append(rw._zmove(st.cmd_z))
        if long_gap:
            out.append(rw._unretract())
    st.moved(tgt)
    rw.bump("moves_clipped")
    return out


def waves(rw, k: int, o, a: Ann) -> list[str] | None:
    """Ripple a top-surface (or sparse-infill) extrusion."""
    st, s, mv = rw.st, rw.s, rw.mv
    feat = a.feature.lower()
    if (o.wave_mode == "top" and feat != "top surface") or \
            (o.wave_mode == "infill" and feat not in ("sparse infill", "internal infill")):
        return None
    if not _xy_extrusion(rw, k):
        return None
    off = o.offsets.get(a.obj[2])
    if off is None:
        return None
    w, tgt, de = mv.words[k], mv.end[k], float(mv.de[k])
    h = max(a.height, 1e-3)
    fn = o.wave.top_dz(h) if o.wave_mode == "top" else o.wave.infill_dz(h)
    pts = move_points(int(mv.arc[k]), mv.ij[k], (st.x, st.y, st.cmd_z), tgt,
                      min(s.max_segment, max(o.wave.wavelength / 16.0, 0.1)))
    dz = np.asarray(fn(pts[:, 0] - off[0], pts[:, 1] - off[1]), dtype=float)
    z = st.cmd_z + dz
    seg_xy = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    share = seg_xy / max(seg_xy.sum(), 1e-12)
    # top: the bead is h + dz high; infill: every layer rides the same wave, nested, same thickness
    fl = np.clip((h + 0.5 * (dz[1:] + dz[:-1])) / h, 0.3, 2.0) if o.wave_mode == "top" else np.ones(len(seg_xy))
    des = de * share * fl
    keep = simplify(np.column_stack([pts[:, 0], pts[:, 1], z]), fl, tol=s.z_tolerance)
    out, cur = [], st.z
    z0 = hold(cur, float(z[0]), s.z_hold)
    if abs(cur - z0) > 1e-9:
        out.append(rw._zmove(z0))
    cur, feed = z0, w.get("F")
    for a_i, b_i in zip(keep[:-1], keep[1:]):
        e_word = st.emit_e(float(des[a_i:b_i].sum()), float((de * share)[a_i:b_i].sum()))
        cur = hold(cur, float(z[b_i]), s.z_hold)
        out.append(rebuild("G1", pts[b_i, 0], pts[b_i, 1], cur, e_word, feed if a_i == keep[0] else None))
    st.real_z = cur if abs(cur - tgt[2]) > 1e-6 else None
    st.moved(tgt)
    rw.raised.add(pts[:, 0], pts[:, 1], z)
    rw.record(a.layer, pts[:, 0], pts[:, 1], z, False)
    rw.bump("wave_moves")
    return out


def bridges(rw, k: int, o, a: Ann) -> list[str] | None:
    """Catenary bridges, and extra plastic in the layer above over the dip."""
    from ..bridges import DipMap, dip_points

    st, s, mv = rw.st, rw.s, rw.mv
    key, lz = a.obj, round(a.layer_z, 3)
    dips = rw.__dict__.setdefault("_dips", {})  # label -> {"z": layer, "map": this layer's, "active": the one below}
    rec = dips.get(key)
    if rec is None or rec["z"] != lz:
        prev = rec["map"] if rec is not None and rec["map"] is not None and rec["map"].any else None
        rec = dips[key] = {"z": lz, "map": None, "active": prev}
    if mv.arc[k] or st.real_z is not None or not _xy_extrusion(rw, k):
        return None
    off = o.offsets.get(key[2])
    if off is None:
        return None
    tgt, de, feed = mv.end[k], float(mv.de[k]), mv.words[k].get("F")
    p0, p1 = (st.x - off[0], st.y - off[1]), (tgt[0] - off[0], tgt[1] - off[1])
    air = o.bridge_air.get(lz)
    feat = a.feature.lower()
    if "bridge" in feat and "internal" not in feat and air is not None:
        pts = dip_points(p0, p1, air, a.height, o.bridge_params)
        if pts is None:
            return None
        if rec["map"] is None:
            rec["map"] = DipMap.around(air.bounds, 0.5)
        rec["map"].add(pts, a.width)
        share = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        share = share / max(share.sum(), 1e-12)
        out = [rebuild("G1", pts[i, 0] + off[0], pts[i, 1] + off[1], st.cmd_z + pts[i, 2],
                       st.emit_e(float(de * share[i - 1]), float(de * share[i - 1])), feed if i == 1 else None)
               for i in range(1, len(pts))]
        st.moved(tgt)
        rw.bump("bridges_curved")
        return out
    active = rec["active"]
    if active is None:
        return None
    # the layer above a curved bridge: fill the dip with extra plastic
    n = max(2, int(math.ceil(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / s.max_segment)) + 1)
    t = np.linspace(0.0, 1.0, n)
    xs, ys = p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t
    depth = active.sample(0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1]))
    if not np.any(depth > 1e-4):
        return None
    h = max(a.height, 1e-3)
    fac = np.minimum((h + depth) / h, 2.0)
    part = de / (n - 1)
    out = [rebuild("G1", xs[i] + off[0], ys[i] + off[1], None, st.emit_e(float(part * fac[i - 1]), float(part)),
                   feed if i == 1 else None) for i in range(1, n)]
    st.moved(tgt)
    rw.bump("bridge_fill_moves")
    return out

"""What the plugin tells the user about a field: stretched layers, tilt, steps in a conformal top..."""

from __future__ import annotations

import math

import numpy as np
import shapely

from .fields import ConformalField, Field
from .geometry.mesh import Mesh
from .planes import SegmentField


def conformal_warnings(fld, mesh, lh: float, head_slope: float | None, build: dict, masks: dict | None = None) -> list:
    """Why a conformal top may end in steps (each step's edge gets walls: lines
    on the top surface), with what would help. Two reasons: the top is steeper
    than conformal.max_angle there (the layers are eased under it), or its low
    parts are too close to the bed for the layers to finish bending within the
    layer thickness limits. ``masks`` (optional) receives the part's top cells ("foot") and those where it ends
    in steps ("stepped") on ``fld.grid``."""
    H, shape, foot = fld.top_H, fld.shape, fld.foot
    if H is None or shape is None or foot is None or not foot.any():
        return []
    out = []
    a = float(build["max_angle"])
    rel = np.where(foot, H - float(H[foot].min()), 0.0)
    eased = foot & (rel - shape > 0.15)  # the layers stay under the top: steeper than the limit
    res = fld.grid.res
    gy, gx = np.gradient(np.where(foot, H, np.nan), res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    inner = foot.copy()  # not at the part's edge (its sides are vertical)
    inner[1:, :] &= foot[:-1, :]
    inner[:-1, :] &= foot[1:, :]
    inner[:, 1:] &= foot[:, :-1]
    inner[:, :-1] &= foot[:, 1:]
    share = float(eased[foot].mean())
    if masks is not None:
        masks["foot"], masks["stepped"] = foot, eased.copy()
    if share > 0.02:
        steep = float(np.nanpercentile(slope[inner], 98)) if inner.any() else a
        msg = (f"conformal: the top is steeper than conformal.max_angle ({a:.0f}\u00b0) over {100 * share:.0f} % of it "
               f"(up to {steep:.0f}\u00b0): the layers can't follow it there, so the top ends in small steps, each "
               "with its own walls (lines on the top surface). Finish with curved top shells "
               "(conformal.top_shells 3) lays shells over the real top instead")
        if head_slope is not None and head_slope > a + 2.0:
            msg += (f". Your print head clears {head_slope:.0f}\u00b0: set Steepest layer slope "
                    f"(conformal.max_angle) to {min(head_slope - 2.0, max(steep + 2.0, a + 5.0)):.0f}\u00b0")
        out.append(msg)
    # how much of the top (where the layers can follow it) the last layer reaches
    X, Y = fld.grid.centers()
    sel = foot & ~eased
    if sel.sum() > 20:
        def short_cells(f) -> np.ndarray:
            phi = np.asarray(f.phi(X[sel], Y[sel], H[sel] - 0.05), dtype=float)
            return phi < phi.max() - lh

        def short(f) -> float:
            return float(np.mean(short_cells(f)))

        cells = short_cells(fld)
        low = float(np.mean(cells))
        if masks is not None:
            masks["stepped"][sel] |= cells
        if low > 0.02:
            lo_r, hi_r = float(build["min_thickness_ratio"]), float(build["max_thickness_ratio"])
            msg = (f"conformal: {100 * low:.0f} % of the top ends below the last layer: its low parts are too close to "
                   f"the bed for the layers to finish bending ({lo_r:g}-{hi_r:g} x the layer height), so the top ends "
                   "in steps there (lines on the top surface)")
            for r in (0.4, 0.3, 0.25):  # a thinner minimum layer that would reach the whole top
                if r >= lo_r:
                    continue
                try:
                    if short(ConformalField.build(mesh, **dict(build, min_thickness_ratio=r))) <= 0.02:
                        msg += f". Thinner layers there reach it: Thinnest layer (conformal.min_thickness_ratio) {r:g}"
                        break
                except Exception:
                    break
            else:
                msg += (". A taller part under the top or a lower start (conformal.start_height) gives them room; "
                        "Curved tops lays shells over the top instead")
            out.append(msg)
    return out


def layer_slope(fld: Field) -> float:
    """tan of the steepest tilt of the layers (an upper bound is fine)."""
    try:
        if isinstance(fld, SegmentField):
            tilts = [float(sg.tilt_deg) for sg in fld.segments]
        elif hasattr(fld, "tilt_deg"):
            tilts = [float(fld.tilt_deg())]
        else:
            tilts = []
    except Exception:
        tilts = []
    if not tilts:
        return 0.5
    return math.tan(math.radians(min(max(tilts), 80.0)))


def tilt_cap(eff) -> float:
    """Largest tilt for automatic cuts: segments.max_tilt, or the global max_tilt if lower."""
    cap = float(eff["segments"].get("max_tilt", 40.0))
    g = float(eff.get("max_tilt") or 0.0)
    return min(cap, g) if g > 0 else cap


def layer_thickness_factor(fld, mesh) -> float:
    """Largest layer thickness across the layer (along its normal) per unit
    of layer height: ``1 / |grad phi|``. A tilted layer is thinner across than
    it is tall (vertical x cos tilt), and that is what the nozzle squashes."""
    v = np.asarray(mesh.vertices, dtype=float)
    if not len(v):
        return 1.0
    # just inside the part: its outer vertices sit on the edges where a field's tilt starts or ends
    d = v.mean(axis=0) - v
    v = v + 0.01 * d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    gx, gy, gz = (np.asarray(g, dtype=float) for g in fld.grad(v[:, 0], v[:, 1], v[:, 2]))
    fac = 1.0 / np.maximum(np.sqrt(gx * gx + gy * gy + gz * gz), 1e-6)
    fac = fac[np.isfinite(fac)]
    return float(fac.max()) if len(fac) else 1.0


def check_thickest_layer(fld, mesh, heights: list, nozzle: float, st) -> None:
    """Warn when stretched layers get too thick for the nozzle to bond them
    (seen with 0.28 mm layers and a cut plane: 0.45 mm on a 0.4 mm nozzle)."""
    try:
        f = layer_thickness_factor(fld, mesh)
        hs = sorted(heights[1:]) or list(heights[:1]) or [0.2]
        h = hs[len(hs) // 2]
        thick = h * f
        if thick > 0.8 * nozzle + 1e-6 and not any(w.startswith("tilted layers are") for w in st.warnings):
            st.warnings.append(f"the thickest non-planar layers are {thick:.2f} mm across, more than 80% of the {nozzle:g} mm "
                               f"nozzle; use thinner layers (about {0.8 * nozzle / f:.2f} mm) or a gentler angle")
    except Exception:  # advisory only
        pass


#: stretched layers beyond this many times the layer height are refused (the
#: configured max_thickness_ratio only warns: the user knows their printer)
HARD_THICKNESS_RATIO = 4.0


def max_tilt_warnings(eff, mode, fld) -> list:
    """Layers that lean more than ``max_tilt`` (Unlayered's "Max tilt angle"): a warning, not a refusal."""
    limit = float(eff.get("max_tilt") or 0.0)
    if limit <= 0:
        return []
    tilts = _tilts(eff, mode, fld)
    return [f"{what} leans {tilt:.0f} deg, past your max tilt angle of {limit:.0f} deg" for tilt, what in tilts if tilt > limit + 1e-6]


def _tilts(eff, mode, fld) -> list:
    if isinstance(fld, SegmentField):
        return [(s.tilt_deg, f"cut {s.name!r}") for s in fld.segments]
    if mode == "waves":
        return [(fld.tilt_deg(), "the wave layers")]
    if mode == "conformal":
        return [(float(eff["conformal"].get("max_angle", 25.0)), "the conformal layers")]
    if hasattr(fld, "angle"):
        return [(float(fld.angle), f"the {mode} layers")]
    return []


TIP_RUB_WARN = 0.15  # mm: 15 deg (0.13 mm with a 0.4 nozzle) is fine, 20 deg (0.18 mm) warns


def tip_rub_warnings(eff, mode, fld, nozzle: float) -> list:
    """Sloped layers: the nozzle's flat tip reaches over the bead printed just
    before it, uphill, by about tip radius x tan(lean). Soft plastic is smoothed;
    with the part fan on it has hardened and the nozzle can catch on it (the
    owner's mushroom on 20 deg cones)."""
    tip = float(eff.get("curved_tops", {}).get("tip_diameter") or 0.0) or 2.5 * nozzle
    out = []
    for tilt, what in _tilts(eff, mode, fld):
        rub = 0.5 * tip * math.tan(math.radians(min(float(tilt), 80.0)))
        if rub > TIP_RUB_WARN:
            out.append(f"{what} lean {tilt:.0f} deg: the nozzle's flat tip rubs the bead printed just before it by up to "
                       f"{rub:.2f} mm. With the part fan on that bead has hardened and the nozzle can catch on it: keep "
                       f"the fan low on these layers or lean them less (15 deg is about "
                       f"{0.5 * tip * math.tan(math.radians(15.0)):.2f} mm)")
    return out


def field_active_from(fld: Field, mesh: Mesh) -> float:
    if isinstance(fld, SegmentField):
        low = fld.lowest_cut(mesh)
        # above z0 the base layers are stretched to fit Orca's layer count (from
        # 1 mm up when the stretch is spread over the part): not planar there
        # any more, even below every cut plane (Orca's own outline at layer phi
        # would print at another height, and could cross the plane)
        if math.isfinite(fld.z0) and fld.c < 1.0 - 1e-9:
            low = min(low, fld.z0)
        return max(0.0, low)
    start = getattr(fld, "start", 0.0)
    return float(start)


def empty_bottom_warning(fld: Field, mesh: Mesh, n: int, first) -> str | None:
    """The first layers came out empty: what stands on the bed belongs to a
    cut segment whose layers start later, after the part under its plane,
    which then starts in mid-air (a steep plane turned the wrong way)."""
    planes = []
    if isinstance(fld, SegmentField) and len(mesh.vertices):
        v = mesh.vertices
        low = v[v[:, 2] <= float(v[:, 2].min()) + 1e-6]
        own = fld.membership(low[:, 0], low[:, 1], low[:, 2] + 0.05)
        planes = sorted({fld.segments[k].name for k in own.tolist() if k >= 0})
    where = f"what stands on the bed is above {', '.join(planes)} and prints" if planes else "the part prints"
    if first is None:
        return f"the tilted layers leave every layer empty: {where} nothing. Check the cut planes"
    phi, geom = first
    pts = np.asarray(shapely.get_coordinates(geom.boundary), dtype=float)
    z = float(np.min(fld.z_of(pts[:, 0], pts[:, 1], np.full(len(pts), phi)))) if len(pts) else math.nan
    msg = (f"the first {n} layers are empty (to {phi:.1f} mm in Orca's layer view): {where} after the part "
           f"under {'it' if planes else 'the planes'}")
    if math.isfinite(z) and z > 1.0:
        msg += f", which starts in mid-air at Z {z:.1f} mm"
    return msg + ". Turn that plane the other way (direction +-180 deg) or move it"

"""Curved tops: the top shells follow the real (curved, sloped) top surface.

This is the classic non-planar top-surface method (Ahlers 2018; fich-l's
OrcaSlicer-Nonplanar; PancakeSlicer and Unlayered "curved tops"):

1. Rasterise the top surface ``H(x, y)`` of the object from its mesh.
2. Curved-top regions: connected areas whose slope is at most ``max_angle``,
   that are actually curved (some slope >= ``min_angle``) and big enough.
3. Planar layers are cut back below a band of ``shells * thickness`` under the
   surface (the plugin edits the layer outlines at ``posSlice``).
4. ``shells`` curved shells are generated, each an offset of the surface,
   and inserted after the planar layer that reaches the shell's top.
5. The head envelope is checked against everything printed before each shell;
   colliding areas fall back to planar and the plan is rebuilt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from shapely.geometry import MultiPolygon

from .collision import ClearanceMap
from .head import HeadEnvelope
from .toolpaths import Shell, ShellPath
from .geometry.raster import Grid, binary_dilate, binary_erode, gaussian_smooth, label_components, rasterize, sample
from .geometry.mesh import Mesh, as_multipolygon
from .geometry.paths import (circularity, concentric_rings, flow_mm3_per_mm, level_polygons,
                              polygons_to_mask,
                              smooth_mask_outline,
                    rectilinear_fill, resample, rings_of, spiral_fill)


@dataclass
class CurvedTopsParams:
    shells: int = 3
    thickness: float = 0.2  # per shell; 0 = use the layer height
    max_angle: float = 25.0
    min_angle: float = 3.0
    min_area: float = 10.0  # mm^2
    resolution: float = 0.25  # raster cell, mm
    line_width: float = 0.42
    fill_angle: float = 45.0
    max_segment: float = 0.4  # resample length along paths, mm
    perimeters: int = 1
    collision_check: bool = True
    collision_resolution: float = 0.25  # 0.5 read the nozzle up to 0.7 mm wider on diagonals: false hits at a dome's rim
    max_iterations: int = 4
    fallback_dilate: float = 1.5  # mm grown around colliding points before retry
    min_flow: float = 0.4
    max_flow: float = 1.8
    ironing: bool = False
    ironing_flow: float = 0.10  # fraction of a full top-shell bead
    ironing_spacing: float = 0.15  # mm
    #: flow of the visible top shell (Unlayered "top surface flow ratio")
    top_flow: float = 1.0
    #: flow of all curved shells by surface slope at 0, 10, 20, 30, 40 deg (Pancake)
    flow_by_slope: tuple = (1.0, 1.0, 1.0, 1.0, 1.0)
    #: raise the top shell and ironing on slopes by tip radius x tan(slope) (Unlayered)
    slope_lift: bool = False
    tip_diameter: float = 0.0  # flat nozzle face; 0 = 2.5 x nozzle diameter
    nozzle_diameter: float = 0.4
    #: top shell pattern: lines | concentric | spiral | auto (spiral on round tops)
    top_pattern: str = "auto"
    #: join fill lines into longer runs (fewer travels and seams)
    continuous: bool = False
    #: optional z ripple (callable (x, y) -> dz), applied to every shell and the ironing
    wave_dz: object = None
    #: shells a full thickness apart across the surface (along its normal), not straight down: on a slope a
    #: shell is ``thickness / cos(slope)`` below the one above and carries that much plastic, else it comes
    #: out ``cos(slope)`` thin and its lines don't meet (steepest counted: 60 deg)
    normal_spacing: bool = True
    #: optional callable (grid) -> slope raster (deg) the spacing follows; default the planned surface's
    #: own slope (conformal shells are planned in layer space but must be thick on the real top)
    spacing_slope: object = None


@dataclass
class CurvedTopsPlan:
    grid: Grid
    region: np.ndarray  # bool mask of curved-top cells
    H: np.ndarray  # top surface height map
    shells: list[Shell]
    layer_cuts: dict[int, object]  # layer index -> shapely area removed from that planar layer
    warnings: list[str] = field(default_factory=list)
    iterations: int = 0
    band: object = None  # depth of the shells under the top per cell (shells x thickness / cos(slope))

    @property
    def empty(self) -> bool:
        return not self.shells



def plan_curved_tops(
    mesh: Mesh,
    layer_tops: np.ndarray,
    layer_heights: np.ndarray,
    params: CurvedTopsParams,
    head: HeadEnvelope | None = None,
    enforce=None,
    block=None,
) -> CurvedTopsPlan:
    """Plan curved tops for one object.

    ``layer_tops``/``layer_heights``: the object's planar layers (print_z and
    height, mm, in the same frame as ``mesh``). ``enforce``/``block``: optional
    XY shapely areas (``enforce`` limits curved tops to those areas).

    When the head still hits after the shrinking passes and whole regions have
    to go, the top is planned again with a gentler steepest slope (3 degrees at
    a time): a head that clears 24 degrees then still gets a curved top up to
    22 degrees instead of none.
    """
    plan, dropped = _plan_once(mesh, layer_tops, layer_heights, params, head, enforce, block)
    if not dropped or head is None or not params.collision_check:
        return plan
    angle = float(params.max_angle)
    floor = max(float(params.min_angle) + 2.0, 6.0)
    for _ in range(4):
        angle -= 3.0
        if angle < floor:
            break
        p2 = replace(params, max_angle=angle)
        plan2, dropped2 = _plan_once(mesh, layer_tops, layer_heights, p2, head, enforce, block)
        if not dropped2 and not plan2.empty:
            if int(plan2.region.sum()) > int(plan.region.sum()):
                plan2.warnings = [f"curved tops: the head doesn't clear {params.max_angle:g} deg slopes here; "
                                  f"curved up to {angle:g} deg instead"] + [w for w in plan2.warnings if "retrying" not in w]
                return plan2
            break
    return plan


def _plan_once(mesh, layer_tops, layer_heights, params, head, enforce, block) -> tuple[CurvedTopsPlan, int]:
    """One planning pass with shrinking retries; also returns how many regions
    were dropped because the head still hit them."""
    dropped = 0
    layer_tops = np.asarray(layer_tops, dtype=float)
    layer_heights = np.asarray(layer_heights, dtype=float)
    lo, hi = mesh.bounds
    res = params.resolution
    grid = Grid.around(lo[0], lo[1], hi[0], hi[1], res, pad=2 * res)
    H, Nz = rasterize(mesh, grid, "top")
    valid = np.isfinite(H)
    raw_slope = np.degrees(np.arccos(np.clip(Nz, 0.0, 1.0)))
    # each triangle has its own normal, so a slope limit on them follows the mesh's facets (a ragged
    # edge on a smooth dome); the limit is applied to the slope averaged over ~0.4 mm, and real
    # creases (a facet more than 3 deg steeper than the limit) still stop the region
    slope = gaussian_smooth(raw_slope, 0.4 / res, valid)
    t = params.thickness if params.thickness > 0 else float(np.median(layer_heights)) if len(layer_heights) else 0.2
    sec = _spacing(params, grid, slope)
    band = params.shells * t * sec
    first_top = float(layer_tops[0]) if len(layer_tops) else 0.2
    cand = valid & (slope <= params.max_angle) & (raw_slope <= params.max_angle + 3.0) & (H - band >= first_top + 0.5 * t)
    if block is not None and not block.is_empty:
        cand &= ~polygons_to_mask(block, grid)
    if enforce is not None:
        cand &= polygons_to_mask(enforce, grid)
    # keep the shells one line width away from steeper top surface they border;
    # at the part's outer edge they run to the edge, so their own perimeter
    # forms the top of the side wall (a planar strip left there would stand
    # above the lower shells and the nozzle would brush it)
    cand = binary_erode(cand | ~valid, max(1, int(round(params.line_width / res)))) & cand
    # a wall between two flat cells (a deck beside a roof) is no slope in the raster: cut the
    # regions there, or one region spans both and its shells drop down the wall
    cand &= ~_below_a_cliff(H, valid, _cliff(params, res, t))
    warnings: list[str] = []
    fallback = np.zeros(grid.shape, dtype=bool)
    plan = None
    for it in range(max(1, params.max_iterations)):
        region = _select_components(cand & ~fallback, H, slope, params, grid, t)
        plan = _build(mesh, grid, H, region, layer_tops, layer_heights, params, t, slope, sec)
        plan.iterations = it + 1
        if not params.collision_check or head is None or plan.empty:
            break
        hits = _collisions(plan, grid, H, valid, layer_tops, head, params)
        if not hits.any():
            break
        grow = max(1, int(round(params.fallback_dilate / res)))
        fallback |= binary_dilate(hits, grow)
        warnings.append(f"curved tops: head collision in {int(hits.sum())} cells, retrying smaller (pass {it + 1})")
    else:
        if plan is not None and not plan.empty and head is not None:
            hits = _collisions(plan, grid, H, valid, layer_tops, head, params)
            if hits.any():
                # a colliding point can lie just outside its region's cells (edge loops):
                # look a few cells around each hit for the region it belongs to
                near = binary_dilate(hits, max(2, int(round(params.line_width / res)) + 1))
                labels = _component_labels(plan.region)
                bad = set(np.unique(labels[near]).tolist()) - {0}
                if not bad:  # nothing to attribute it to: drop every region rather than risk it
                    bad = set(np.unique(labels).tolist()) - {0}
                warnings.append(f"curved tops: dropped {len(bad)} region(s) that still collide")
                dropped = len(bad)
                keep = plan.region & ~np.isin(_component_labels(plan.region), list(bad))
                plan = _build(mesh, grid, H, keep, layer_tops, layer_heights, params, t, slope, sec)
    assert plan is not None
    plan.warnings = warnings + plan.warnings
    return plan, dropped


def count_collisions(plan: CurvedTopsPlan, layer_tops, head: HeadEnvelope, params: CurvedTopsParams) -> int:
    """How many separate areas of a planned curved top the head may touch
    (the head check's "warn" mode: report, don't change the plan)."""
    if plan.empty:
        return 0
    hits = _collisions(plan, plan.grid, plan.H, np.isfinite(plan.H), np.asarray(layer_tops, dtype=float), head, params)
    return int(label_components(hits)[1]) if hits.any() else 0


def _component_labels(mask):
    return label_components(mask)[0]


def _cliff(params, res: float, t: float) -> float:
    """A height step (mm) between neighbouring cells that is a wall, not a slope."""
    return max(4.0 * t, 3.0 * res * math.tan(math.radians(min(params.max_angle + 15.0, 80.0))))


def _neighbours(A: np.ndarray, fill: float) -> np.ndarray:
    """The 8 neighbours of every cell, stacked (``fill`` past the edge)."""
    P = np.pad(A, 1, constant_values=fill)
    ny, nx = A.shape
    return np.stack([P[1 + dj:1 + dj + ny, 1 + di:1 + di + nx] for dj in (-1, 0, 1) for di in (-1, 0, 1) if dj or di])


def _below_a_cliff(H: np.ndarray, valid: np.ndarray, cliff: float) -> np.ndarray:
    """Cells with a neighbour more than ``cliff`` higher (the foot of a wall)."""
    Hf = np.where(valid, H, -np.inf)
    with np.errstate(invalid="ignore"):  # -inf - -inf past the part
        return valid & (_neighbours(Hf, -np.inf).max(axis=0) - Hf > cliff)


def _own_heights(H: np.ndarray, cm: np.ndarray, cliff: float, reach: int = 3) -> np.ndarray:
    """``H`` on a region's cells and on the cells around it that continue its
    surface (no wall between); NaN elsewhere. Its shells take their heights from
    this, so their edge never blends in another surface's height."""
    E = np.where(cm, H, np.nan)
    for _ in range(reach):  # the region's heights carried a few cells out
        nb = _neighbours(E, np.nan)
        cnt = np.isfinite(nb).sum(axis=0)
        mean = np.nansum(nb, axis=0) / np.maximum(cnt, 1)
        E = np.where(np.isnan(E) & (cnt > 0), mean, E)
    ring = ~cm & np.isfinite(E) & np.isfinite(H) & (np.abs(H - E) <= cliff)
    return np.where(cm | ring, H, np.nan)


def _split_at_jumps(pts3: np.ndarray, flow: np.ndarray, cliff: float) -> list:
    """A shell path cut where it would climb or drop like a wall (last guard)."""
    d = np.diff(pts3, axis=0)
    jump = np.abs(d[:, 2]) > np.maximum(cliff, 3.0 * np.hypot(d[:, 0], d[:, 1]))
    if not jump.any():
        return [(pts3, flow)]
    out, a = [], 0
    for i in np.nonzero(jump)[0].tolist() + [len(pts3) - 1]:
        if i - a >= 1:
            out.append((pts3[a:i + 1], flow[a:i]))
        a = i + 1
    return out


def _select_components(cand, H, slope, params, grid, t):
    labels, n = label_components(cand)
    keep = np.zeros(cand.shape, dtype=bool)
    cell_area = grid.res * grid.res
    for lab in range(1, n + 1):
        m = labels == lab
        area = m.sum() * cell_area
        if area < params.min_area:
            continue
        if slope[m].max() < params.min_angle:
            continue  # flat: planar slicing is already perfect
        if np.ptp(H[m]) < 0.5 * t:
            continue  # curved but within half a layer: nothing to gain
        keep |= m
    return keep


def _floor_heights(Hb, layer_tops, layer_heights, band, t):
    """Top of the highest planar layer kept under each cell (or -inf)."""
    # planar layer L is kept at a cell when top_L <= H - band + 0.5 h_L
    h_med = float(np.median(layer_heights)) if len(layer_heights) else t
    thresh = Hb - band + 0.5 * h_med
    idx = np.searchsorted(layer_tops, thresh, side="right") - 1
    floor = np.where(idx >= 0, layer_tops[np.clip(idx, 0, len(layer_tops) - 1)], -np.inf)
    return floor


def _slope_flow(params, deg: np.ndarray) -> np.ndarray:
    table = np.asarray(params.flow_by_slope, dtype=float).reshape(-1)
    if table.size == 0 or np.allclose(table, 1.0):
        return np.ones_like(deg)
    xs = np.arange(table.size) * 10.0
    return np.interp(np.nan_to_num(deg, nan=0.0), xs, table)


def _spacing(params, grid, slope) -> np.ndarray:
    """1 / cos(slope) per cell (1 with normal_spacing off): how far apart the shells are straight down
    so they are a full thickness apart across the surface."""
    if not params.normal_spacing:
        return np.ones(grid.shape)
    deg = params.spacing_slope(grid) if params.spacing_slope is not None else slope
    if deg is None:
        return np.ones(grid.shape)
    deg = np.clip(np.nan_to_num(np.asarray(deg, dtype=float), nan=0.0), 0.0, 60.0)
    return 1.0 / np.cos(np.radians(deg))


def _top_shell_lines(geom, params, w, k, slope_r):
    """2D paths of one shell: [(role, polyline, closed)]."""
    out = []
    pattern = params.top_pattern if k == 1 else "lines"
    if pattern == "auto":
        round_ = circularity(geom) >= 0.75
        median_slope = float(np.nanmedian(slope_r)) if slope_r.size else 0.0
        pattern = "spiral" if (round_ and median_slope >= 12.0) else "lines"
    if pattern == "spiral":
        sp = spiral_fill(geom, w, 0.5 * w, params.max_segment)
        if sp is not None:
            return [("fill", sp, False)]
        pattern = "concentric"  # not star-shaped / has holes
    if pattern == "concentric":
        for depth, rings in enumerate(concentric_rings(geom, w, 0.5 * w)):
            role = "perimeter" if depth < params.perimeters else "fill"
            out.extend((role, r, True) for r in rings)
        return out
    for p in range(params.perimeters):
        ring_geom = geom.buffer(-(p + 0.5) * w, join_style="mitre", mitre_limit=2.0)
        for ring in rings_of(ring_geom):
            out.append(("perimeter", ring, True))
    inner = geom.buffer(-(params.perimeters * w + 0.35 * w), join_style="mitre", mitre_limit=2.0)
    angle = params.fill_angle + (90.0 if (k % 2) else 0.0)
    for line in rectilinear_fill(inner, w, angle, max_connector=10.0 if params.continuous else 2.5):
        out.append(("fill", line, False))
    return out


def _build(mesh, grid, H, region, layer_tops, layer_heights, params, t, slope=None, sec=None) -> CurvedTopsPlan:
    if sec is None:
        sec = np.ones(grid.shape)
    band = params.shells * t * sec  # per cell: the shells lie a full thickness apart across the surface
    plan = CurvedTopsPlan(grid=grid, region=region, H=H, shells=[], layer_cuts={}, band=band)
    if not region.any():
        return plan
    Hr = np.where(region, H, np.nan)
    # the region's outline, smooth (the cells' staircase made the edge loop zigzag and bob on
    # slopes); the floor reaches a few cells past the cells so the smooth outline has one everywhere
    labels, n = label_components(region)
    outlines = {comp: smooth_mask_outline(labels == comp, grid) for comp in range(1, n + 1)}
    outline = shapely.union_all([g for g in outlines.values() if not g.is_empty]) if n else None
    grown = binary_dilate(region, 3) & np.isfinite(H)
    floor = _floor_heights(np.where(grown, H, -np.inf), layer_tops, layer_heights, band, t)
    # ---- planar layer cuts: remove material above the floor inside the region, up to its outline.
    # Layer L goes where the top is under ``top_L + band - h/2`` (the floor rule): that level line of
    # the top surface, traced between the grid points, so Orca's walls along the cut follow the part
    # smoothly instead of the cells' staircase (the flat top under the shells came out bumpy)
    zmin_r = float(np.nanmin(Hr))
    h_med = float(np.median(layer_heights)) if len(layer_heights) else t
    Hg = np.where(grown, H, np.nan)
    for L, top in enumerate(layer_tops):
        if top <= zmin_r - float(np.nanmax(np.where(region, band, np.nan))) or outline is None:
            continue
        m = grown & (top > floor + 1e-9)
        if m.any():
            below = level_polygons(top + band - 0.5 * h_med - Hg, grid, 0.0)
            cut = as_multipolygon(shapely.make_valid(outline.intersection(below)))
            cut = MultiPolygon([g for g in cut.geoms if g.area > 0.01])
            if not cut.is_empty:
                plan.layer_cuts[L] = cut
    # ---- shells per connected component
    w = params.line_width
    cliff = _cliff(params, grid.res, t)
    for comp in range(1, n + 1):
        cm = labels == comp
        geom = outlines[comp]
        if geom.is_empty:
            continue
        Hc = _own_heights(H, cm, cliff)
        slope_r = slope[cm] if slope is not None else np.zeros(0)
        for k in range(params.shells, 0, -1):  # bottom shell first
            shell = Shell(comp, k, -1, w, t, flow_mm3_per_mm(w, t))
            polys2d = _top_shell_lines(geom, params, w, k, slope_r)
            for role, xy, closed in polys2d:
                pts2 = resample(xy, params.max_segment, closed=False)
                if len(pts2) < 2:
                    continue
                sec_p = np.nan_to_num(np.asarray(sample(sec, grid, pts2[:, 0], pts2[:, 1]), dtype=float), nan=1.0)
                z = sample(Hc, grid, pts2[:, 0], pts2[:, 1]) - (k - 1) * t * sec_p
                z = np.where(np.isfinite(z), z, np.nan)
                if np.isnan(z).any():
                    # outside the raster: nearest valid value along the path
                    good = ~np.isnan(z)
                    if not good.any():
                        continue
                    z = np.interp(np.arange(len(z)), np.nonzero(good)[0], z[good])
                if params.wave_dz is not None:
                    z = z + params.wave_dz(pts2[:, 0], pts2[:, 1])
                deg = sample(slope, grid, pts2[:, 0], pts2[:, 1]) if slope is not None else np.zeros(len(z))
                if k == 1 and params.slope_lift:
                    z = z + _tip_lift(params, deg, t)
                pts3 = np.column_stack([pts2, z])
                mid = 0.5 * (pts3[1:] + pts3[:-1])
                if k == params.shells:
                    fl = sample(np.where(np.isfinite(floor), floor, np.nan), grid, mid[:, 0], mid[:, 1])
                    thick = mid[:, 2] - fl
                    if k == 1 and params.slope_lift:
                        thick = thick - _tip_lift(params, 0.5 * (deg[1:] + deg[:-1]), t)  # lift adds no material
                    flow = np.where(np.isfinite(thick), thick / t, 1.0)
                    flow = np.clip(flow, params.min_flow, params.max_flow)
                else:  # the gap to the shell below: a full thickness across the surface
                    flow = np.clip(0.5 * (sec_p[1:] + sec_p[:-1]), params.min_flow, params.max_flow)
                flow = flow * _slope_flow(params, 0.5 * (deg[1:] + deg[:-1]))
                if k == 1:
                    flow = flow * params.top_flow
                pieces = _split_at_jumps(pts3, flow, cliff)
                for q, f in pieces:
                    shell.paths.append(ShellPath(q, f, role, closed and len(pieces) == 1))
            if not shell.paths:
                continue
            if k == 1 and params.ironing:
                plan.shells.append(_ironing_shell(comp, geom, Hc, grid, params, t, layer_tops, slope))
            top = shell.max_z
            # printed after the first planar layer reaching (almost) the shell top
            idx = int(np.searchsorted(layer_tops, top - 0.5 * t, side="left"))
            shell.insert_after_layer = min(idx, len(layer_tops) - 1)
            plan.shells.append(shell)
    # shells of one component must not be printed out of order
    for comp in range(1, n + 1):
        ss = sorted((s for s in plan.shells if s.component == comp), key=lambda s: -s.index)  # 0 = ironing, last
        last = -1
        for s in ss:
            s.insert_after_layer = max(s.insert_after_layer, last)
            last = s.insert_after_layer
    return plan


def _tip_lift(params, deg, t) -> np.ndarray:
    """Unlayered's tip lift: the flat nozzle face touches a slope with its
    uphill edge, so lines run tip_radius x tan(slope) higher (capped at a layer)."""
    tip = params.tip_diameter if params.tip_diameter > 0 else 2.5 * params.nozzle_diameter
    lift = 0.5 * tip * np.tan(np.radians(np.clip(np.nan_to_num(deg, nan=0.0), 0.0, 60.0)))
    return np.minimum(lift, t)


def _ironing_shell(comp, geom, H, grid, params, t, layer_tops, slope=None) -> Shell:
    """A low-flow pass over the top shell, on the surface itself."""
    w = params.line_width
    iron = Shell(comp, 0, -1, w, t, params.ironing_flow * flow_mm3_per_mm(w, t), role="Ironing")
    inner = geom.buffer(-0.5 * w, join_style="mitre", mitre_limit=2.0)
    for line in rectilinear_fill(inner, params.ironing_spacing, params.fill_angle + 45.0):
        pts2 = resample(line, params.max_segment)
        if len(pts2) < 2:
            continue
        z = sample(H, grid, pts2[:, 0], pts2[:, 1])
        if np.isnan(z).any():
            continue
        if params.wave_dz is not None:
            z = z + params.wave_dz(pts2[:, 0], pts2[:, 1])
        if params.slope_lift and slope is not None:
            z = z + _tip_lift(params, sample(slope, grid, pts2[:, 0], pts2[:, 1]), t)
        iron.paths.append(ShellPath(np.column_stack([pts2, z]), np.ones(len(pts2) - 1), "ironing"))
    idx = int(np.searchsorted(layer_tops, (iron.max_z if iron.paths else 0.0) - 0.5 * t, side="left"))
    iron.insert_after_layer = min(idx, len(layer_tops) - 1)
    return iron


def _collisions(plan: CurvedTopsPlan, grid: Grid, H, valid, layer_tops, head: HeadEnvelope, params) -> np.ndarray:
    """Cells (on the plan grid) where a shell point collides."""
    hits = np.zeros(grid.shape, dtype=bool)
    cres = max(params.collision_resolution, grid.res)
    lo_x, lo_y = grid.x0, grid.y0
    hi_x, hi_y = grid.x0 + grid.nx * grid.res, grid.y0 + grid.ny * grid.res
    pad = min(head.reach(), 120.0)
    cg = Grid.around(lo_x, lo_y, hi_x, hi_y, cres, pad=pad)
    # object top surface on the coarse grid (max of the fine cells inside); where the flat layers are cut back
    # under the shells (the cuts follow the smooth outline, a little past the region's cells) they end a shell
    # band lower: that is lowered on the fine grid first, so a coarse cell half inside the cut keeps the rest
    if plan.band is not None:
        band = plan.band
    else:
        band = plan.shells[0].thickness * sum(1 for t in plan.shells if t.index >= 1 and t.component == plan.shells[0].component) \
            if plan.shells else 0.0
    cut = plan.region.copy()
    if plan.layer_cuts:
        cut |= polygons_to_mask(shapely.union_all(list(plan.layer_cuts.values())), grid)
    Hlow = _resample_max(np.where(cut & np.isfinite(H), H - band, H), grid, cg)
    shells_by_comp: dict[int, list[Shell]] = {}
    for s in plan.shells:
        shells_by_comp.setdefault(s.component, []).append(s)
    for comp, shells in shells_by_comp.items():
        shells.sort(key=lambda s: -s.index)  # bottom first
        for n_done, s in enumerate(shells):
            z_layer = float(layer_tops[s.insert_after_layer])
            # material: planar part of the object up to the current layer, lowered where it is cut back (floor)...
            M = np.where(np.isfinite(Hlow), np.minimum(Hlow, z_layer), -np.inf)
            # ...plus the shells of this component already printed
            for prev in shells[:n_done]:
                pts = np.vstack([p.points for p in prev.paths])
                i, j = cg.cell_of(pts[:, 0], pts[:, 1])
                np.maximum.at(M, (j, i), pts[:, 2])
            # the shells follow slopes up to max_angle; a cell holds its highest
            # point, which reads up to half a cell diagonal x tan(slope) too high
            # next to the tip (seen: every hit on a 25 deg fan top was this, <= 0.23 mm)
            tol = 0.5 * math.sqrt(2.0) * cres * math.tan(math.radians(min(params.max_angle, 60.0))) + 0.05
            pts = np.vstack([p.points for p in s.paths])
            cmap = ClearanceMap(head, M, cg, nozzle_tolerance=tol, min_tip_z=float(pts[:, 2].min()))
            rep = cmap.check(pts)
            if rep.any:
                bad = pts[rep.colliding]
                fi, fj = grid.cell_of(bad[:, 0], bad[:, 1])
                hits[fj, fi] = True
    return hits


def _resample_max(A, src: Grid, dst: Grid):
    X, Y = src.centers()
    i, j = dst.cell_of(X.ravel(), Y.ravel())
    out = np.full(dst.shape, -np.inf)
    vals = np.where(np.isfinite(A.ravel()), A.ravel(), -np.inf)
    np.maximum.at(out, (j, i), vals)
    return out

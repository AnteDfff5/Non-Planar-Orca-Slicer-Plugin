"""Curved bottom shells: the first shells over a gently curved underside follow it.

PancakeSlicer's "curved bottom shells" (independent code). The underside of a
part that sits on support (a shallow vault, a lid, the bottom of a cap) is
normally printed as flat steps on the support's flat steps. Here the first
``shells`` shells above such an underside follow the real surface:

1. Rasterise the part's bottom surface ``B(x, y)`` (lowest skin above each XY).
2. Regions: gently sloped undersides (``max_angle``) that are curved, away
   from the bed, with enough material above them.
3. Each region is split into height bands so its shells can be printed after
   the support under them is finished and before any planar layer above them.
4. Orca's slicing is left alone (so its supports still reach the real
   underside); the planar moves inside the band are removed from the G-code
   instead, and the shells are inserted after the layer that finishes the
   support. Later travels that cross a finished shell are lifted over it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import MultiPolygon

from .collision import ClearanceMap
from .toolpaths import Shell, ShellPath
from .head import HeadEnvelope
from .geometry.raster import Grid, binary_dilate, binary_erode, label_components, rasterize, sample
from .geometry.mesh import Mesh, as_multipolygon
from .geometry.paths import flow_mm3_per_mm, mask_to_polygons, rectilinear_fill, resample, rings_of, smooth_mask_outline


@dataclass
class BottomParams:
    shells: int = 2
    thickness: float = 0.2
    max_angle: float = 10.0
    min_angle: float = 1.0
    min_area: float = 10.0
    resolution: float = 0.25
    line_width: float = 0.42
    fill_angle: float = 45.0
    max_segment: float = 0.4
    perimeters: int = 1
    collision_check: bool = True
    collision_resolution: float = 0.5
    min_flow: float = 0.4
    max_flow: float = 1.8


@dataclass
class Obstacle:
    after_layer: int  # printed after this planar layer
    footprint: object  # shapely, object frame
    z_top: float  # highest shell point
    component: int = 0


@dataclass
class BottomPlan:
    grid: Grid
    region: np.ndarray
    B: np.ndarray
    shells: list[Shell] = field(default_factory=list)
    clips: dict[int, object] = field(default_factory=dict)  # planar layer -> area whose moves are removed
    obstacles: list[Obstacle] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.shells


def plan_curved_bottoms(mesh: Mesh, layer_tops, layer_heights, params: BottomParams,
                        head: HeadEnvelope | None = None, block=None) -> BottomPlan:
    from .geometry.paths import polygons_to_mask

    layer_tops = np.asarray(layer_tops, dtype=float)
    layer_heights = np.asarray(layer_heights, dtype=float)
    lo, hi = mesh.bounds
    res = params.resolution
    grid = Grid.around(lo[0], lo[1], hi[0], hi[1], res, pad=2 * res)
    B, Nz = rasterize(mesh, grid, "bottom")
    H, _ = rasterize(mesh, grid, "top")
    valid = np.isfinite(B) & np.isfinite(H)
    slope = np.degrees(np.arccos(np.clip(Nz, 0.0, 1.0)))
    t = params.thickness
    h = float(np.median(layer_heights)) if len(layer_heights) else t
    n = max(1, int(params.shells))
    first_top = float(layer_tops[0]) if len(layer_tops) else h
    cand = valid & (slope <= params.max_angle) & (B >= first_top + 0.5 * h) & (H - B >= (n + 1) * t + h)
    if block is not None and not block.is_empty:
        cand &= ~polygons_to_mask(block, grid)
    cand = binary_erode(cand, max(1, int(round(params.line_width / res))))
    plan = BottomPlan(grid=grid, region=np.zeros(grid.shape, bool), B=B)
    labels, nlab = label_components(cand)
    region = np.zeros(grid.shape, bool)
    for lab in range(1, nlab + 1):
        m = labels == lab
        if m.sum() * res * res < params.min_area:
            continue
        if slope[m].max() < params.min_angle and np.ptp(B[m]) < 0.5 * h:
            continue  # flat underside: planar is already right
        region |= m
    plan.region = region
    if not region.any():
        return plan
    # height bands: every band's shells fit between "support done" and "next planar layer"
    delta = max(0.25 * h, n * t - 0.75 * h)
    labels, nlab = label_components(region)
    patch_id = np.zeros(grid.shape, dtype=np.int64)
    next_id = 1
    for lab in range(1, nlab + 1):
        m = labels == lab
        bmin = float(B[m].min())
        band = np.floor(np.where(m, B - bmin, 0.0) / delta).astype(np.int64)
        for j in np.unique(band[m]):
            pm = m & (band == j)
            sub, ns = label_components(pm)
            for q in range(1, ns + 1):
                cell = sub == q
                if cell.sum() * res * res >= 0.25 * params.min_area:
                    patch_id[cell] = next_id
                    next_id += 1
    plan.region = patch_id > 0
    # kept planar layers: layer L stays at a cell when its bottom is at or above
    # the band top minus half a layer; ceiling C = bottom of the first kept layer
    bottoms = layer_tops - layer_heights
    band_top = B + n * t - 0.5 * h
    # smooth outlines (not the cells' staircase), with the ceiling a few cells past the cells
    outlines = {pid: smooth_mask_outline(patch_id == pid, grid) for pid in range(1, next_id)}
    grown = binary_dilate(plan.region, 3) & valid
    idx = np.searchsorted(bottoms, np.where(grown, band_top, np.inf), side="left")
    ceiling = np.where(grown & (idx < len(bottoms)), bottoms[np.clip(idx, 0, len(bottoms) - 1)], np.nan)
    w = params.line_width
    for pid in range(1, next_id):
        pm = patch_id == pid
        if not pm.any():
            continue
        geom = outlines[pid]
        if geom.is_empty:
            continue
        bmax = float(B[pm].max())
        after = int(np.searchsorted(layer_tops, bmax, side="left"))
        after = min(after, len(layer_tops) - 1)
        z_top = -math.inf
        for k in range(1, n + 1):  # k = 1 lies on the support
            shell = Shell(1000 + pid, n + 1 - k, after, w, t, flow_mm3_per_mm(w, t),
                          role="Bottom surface" if k == 1 else "Internal solid infill")
            lines = []
            for p in range(params.perimeters):
                for ring in rings_of(geom.buffer(-(p + 0.5) * w, join_style="mitre", mitre_limit=2.0)):
                    lines.append(("perimeter", ring, True))
            inner = geom.buffer(-(params.perimeters * w + 0.35 * w), join_style="mitre", mitre_limit=2.0)
            for line in rectilinear_fill(inner, w, params.fill_angle + (90.0 if k % 2 else 0.0)):
                lines.append(("fill", line, False))
            for role, xy, closed in lines:
                pts2 = resample(xy, params.max_segment)
                if len(pts2) < 2:
                    continue
                b = sample(B, grid, pts2[:, 0], pts2[:, 1])
                if np.isnan(b).any():
                    continue
                z = b + k * t
                if k == n:  # the last shell meets the first kept planar layer
                    c = sample(ceiling, grid, pts2[:, 0], pts2[:, 1])
                    z = np.where(np.isfinite(c), c, z)
                below = b + (k - 1) * t
                mid_t = 0.5 * ((z - below)[1:] + (z - below)[:-1])
                flow = np.clip(mid_t / t, params.min_flow, params.max_flow)
                shell.paths.append(ShellPath(np.column_stack([pts2, z]), flow, role, closed))
            if shell.paths:
                plan.shells.append(shell)
                z_top = max(z_top, shell.max_z)
        if math.isfinite(z_top):
            plan.obstacles.append(Obstacle(after, geom.buffer(0.5 * w), z_top, 1000 + pid))
    if params.collision_check and head is not None and plan.shells:
        bad = _check(plan, grid, H, layer_tops, head, params)
        if bad:
            plan.warnings.append(f"curved bottoms: dropped {len(bad)} patch(es) the head would hit")
            plan.shells = [s for s in plan.shells if s.component not in bad]
            plan.obstacles = [o for o in plan.obstacles if o.component not in bad]
            for c in bad:
                patch_id[patch_id == c - 1000] = 0
    plan.region = patch_id > 0
    # planar moves to remove: layers whose middle is above the underside and
    # below the ceiling, inside the patches that kept their shells (up to their outlines)
    kept = [outlines[pid] for pid in np.unique(patch_id[patch_id > 0]).tolist() if not outlines[pid].is_empty]
    outline = shapely.union_all(kept) if kept else None
    grown = binary_dilate(plan.region, 3) & valid
    mids = layer_tops - 0.5 * layer_heights
    for L, mid in enumerate(mids):
        if outline is None:
            break
        m = grown & (mid > B) & (mid < np.nan_to_num(ceiling, nan=-np.inf))
        if m.any():
            clip = as_multipolygon(shapely.make_valid(outline.intersection(mask_to_polygons(m, grid))))
            clip = MultiPolygon([g for g in clip.geoms if g.area > 0.01])
            if not clip.is_empty:
                plan.clips[L] = clip
    return plan


def _check(plan, grid, H, layer_tops, head, params) -> set:
    """Patches whose shells would collide with what is printed before them."""
    cres = max(params.collision_resolution, grid.res)
    pad = min(head.reach(), 120.0)
    cg = Grid.around(grid.x0, grid.y0, grid.x0 + grid.nx * grid.res, grid.y0 + grid.ny * grid.res, cres, pad=pad)
    X, Y = grid.centers()
    i, j = cg.cell_of(X.ravel(), Y.ravel())
    Hc = np.full(cg.shape, -np.inf)
    np.maximum.at(Hc, (j, i), np.where(np.isfinite(H.ravel()), H.ravel(), -np.inf))
    Bc = np.full(cg.shape, np.inf)
    np.minimum.at(Bc, (j, i), np.where(np.isfinite(plan.B.ravel()), plan.B.ravel(), np.inf))
    regc = np.zeros(cg.shape, bool)
    regc[j[plan.region.ravel()], i[plan.region.ravel()]] = True
    bad = set()
    for s in sorted(plan.shells, key=lambda s: (s.component, -s.index)):
        z_layer = float(layer_tops[s.insert_after_layer])
        M = np.where(np.isfinite(Hc), np.minimum(Hc, z_layer), -np.inf)
        M = np.where(regc, np.where(np.isfinite(Bc), Bc - 0.2, -np.inf), M)  # support under the vault
        pts = np.vstack([p.points for p in s.paths])
        cmap = ClearanceMap(head, M, cg, min_tip_z=float(pts[:, 2].min()))
        if cmap.check(pts).any:
            bad.add(s.component)
    return bad

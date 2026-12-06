"""Automatic cut planes for leaning branches (a 3-axis take on Unlayered's
skeleton cuts).

The part is sliced coarsely and its islands are tracked up through the
layers into branches (a branch ends where islands split or merge). Along each
branch the island centroid path gives the lean. Every run of layers that
leans steadily by more than ``min_lean`` gets a cut plane at its start: it is
tilted towards the lean by ``min(lean, max_tilt)`` and bounded to that
branch's footprint. Layers above it then run across the branch instead of
stacking it as an overhang.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely

from .planes import Segment
from .geometry.mesh import Mesh, MeshSlicer, as_multipolygon


@dataclass
class Branch:
    layers: list[int] = field(default_factory=list)  # layer indices, bottom-up
    islands: list = field(default_factory=list)  # shapely polygons, one per layer
    parent: int = -1


def track_branches(mesh: Mesh, dz: float = 1.0, min_area: float = 1.0):
    lo, hi = mesh.bounds
    zs = np.arange(lo[2] + dz / 2, hi[2], dz)
    sl = MeshSlicer(mesh)
    layers = []
    for z in zs:
        geom = sl.slice(float(z))
        layers.append([p for p in as_multipolygon(geom).geoms if p.area >= min_area])
    branches: list[Branch] = []
    owner_prev: list[int] = []
    for k, islands in enumerate(layers):
        owner_cur = []
        prev = layers[k - 1] if k else []
        # overlap graph between consecutive layers
        links_down = [[j for j, q in enumerate(prev) if p.intersects(q)] for p in islands]
        links_up = {}
        for i, js in enumerate(links_down):
            for j in js:
                links_up.setdefault(j, []).append(i)
        for i, p in enumerate(islands):
            js = links_down[i]
            if len(js) == 1 and len(links_up.get(js[0], [])) == 1:
                b = owner_prev[js[0]]  # straight continuation
                branches[b].layers.append(k)
                branches[b].islands.append(p)
            else:
                parent = owner_prev[js[0]] if js else -1
                branches.append(Branch([k], [p], parent))
                b = len(branches) - 1
            owner_cur.append(b)
        owner_prev = owner_cur
    return zs, branches


def auto_cuts(mesh: Mesh, max_tilt: float = 30.0, min_lean: float = 10.0, min_length: float = 5.0,
              dz: float = 1.0, smooth: int = 2) -> list[Segment]:
    zs, branches = track_branches(mesh, dz)
    cuts: list[Segment] = []
    t_min = math.tan(math.radians(min_lean))
    for bi, br in enumerate(branches):
        n = len(br.layers)
        if n * dz < min_length:
            continue
        cen = np.array([[p.centroid.x, p.centroid.y] for p in br.islands])
        z = zs[br.layers]
        # lateral velocity per layer (centroid drift per mm of height), smoothed
        v = np.gradient(cen, z, axis=0) if n > 1 else np.zeros((n, 2))
        raw_speed = np.hypot(v[:, 0], v[:, 1])
        if smooth > 0 and n > 2 * smooth:
            kern = np.ones(2 * smooth + 1) / (2 * smooth + 1)
            v = np.column_stack([np.convolve(np.pad(v[:, i], smooth, mode="edge"), kern, mode="valid") for i in range(2)])
        speed = np.hypot(v[:, 0], v[:, 1])
        leaning = speed >= t_min
        # runs of steady lean
        k = 0
        while k < n:
            if not leaning[k]:
                k += 1
                continue
            e = k
            while e + 1 < n and leaning[e + 1]:
                e += 1
            # smoothing smears the start downwards: begin where the raw drift leans
            while k < e and raw_speed[k] < t_min:
                k += 1
            if (e - k + 1) * dz >= min_length:
                vv = v[k : e + 1].mean(axis=0)
                lean = math.degrees(math.atan(float(np.hypot(*vv))))
                tilt = min(lean, max_tilt)
                u = vv / max(np.hypot(*vv), 1e-12)
                nrm = (math.sin(math.radians(tilt)) * u[0], math.sin(math.radians(tilt)) * u[1], math.cos(math.radians(tilt)))
                origin = (float(cen[k, 0]), float(cen[k, 1]), float(z[k] - 0.5 * dz))
                foot = shapely.union_all(br.islands[k:]).buffer(0.5)
                cuts.append(Segment(origin=origin, normal=nrm, footprint=foot, name=f"auto:{bi}:{k}"))
            k = e + 1
    # keep footprints of different cuts apart where they are not nested
    for i, a in enumerate(cuts):
        for j, b in enumerate(cuts):
            if i != j and a.footprint is not None and b.footprint is not None and b.origin[2] > a.origin[2]:
                if not a.footprint.contains(shapely.Point(b.origin[0], b.origin[1])):
                    a.footprint = a.footprint.difference(b.footprint)
    return cuts

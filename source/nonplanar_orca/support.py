"""Which support still holds something up once the layers are non-planar.

Orca plans supports in layer space (see :mod:`.fields`). There a cut plane
leaves a gap under the part above it, and layers that are stretched to fit
make overhangs look flatter than they print. So Orca supports surfaces that
print fine with the real layers: in OrcaSlicer a 45-degree bracket arm with a
20-degree cut plane got 160 mm (normal) to 260 mm (tree) of support standing
beside it, where with flat layers it got none.

This module decides in real space which surfaces need support, and which
support points can be holding one of them up.

*Which surfaces.* Layers are the surfaces ``phi(x, y, z) = const``, stacked
vertically, so a bead rests on the layer under it at the same XY. The
overhang per layer is then the slope of the surface after the shear
``(x, y, z) -> (x, y, phi / phi_z)``. Its normal is
``n' = (nx - nz gx/gz, ny - nz gy/gz, nz)``, and the surface needs support
when it faces down and its slope from horizontal is under Orca's threshold
angle. With flat layers this is Orca's own rule.

*Which support.* A support point is kept when such a surface is above it,
within a cone: horizontal distance <= ``reach`` + (height under the surface)
x tan(``cone_deg``). The cone covers tree branches leaning towards what they
hold. Anything at or below the part's bottom (a raft) is always kept.
"""

from __future__ import annotations

import math

import numpy as np

from .geometry.mesh import Mesh


def auto_threshold(layer_height: float, line_width: float) -> float:
    """Orca's threshold 0 means "support what overhangs by more than half a
    line per layer": that slope, plus 5 degrees to be on the safe side."""
    lw = max(float(line_width), 1e-3)
    return min(60.0, max(30.0, math.degrees(math.atan2(float(layer_height), 0.5 * lw)) + 5.0))


class SupportNeed:
    """``needed(x, y, z)``: True where a support point holds up a surface that
    needs it with the real layers. Coordinates are the mesh's."""

    def __init__(self, mesh: Mesh, field, threshold_deg: float = 30.0, res: float = 0.5,
                 reach: float = 2.5, cone_deg: float = 60.0, max_margin: float = 80.0):
        self.res = float(res)
        self.reach = float(reach)
        self.t = math.tan(math.radians(cone_deg))
        v, f = np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces)
        lo, hi = v.min(axis=0), v.max(axis=0)
        self.zmin = float(lo[2])
        tri = v[f]
        self.faces_needing = 0
        samples = self._needing_samples(tri, field, float(threshold_deg))
        #: points (mesh frame) on the surfaces that need support
        self.samples = samples
        margin = min(max_margin, self.reach + float(hi[2] - lo[2]) * self.t) + 2 * self.res
        self.x0, self.y0 = float(lo[0]) - margin, float(lo[1]) - margin
        self.nx = int(np.ceil((hi[0] - self.x0 + margin) / self.res)) + 1
        self.ny = int(np.ceil((hi[1] - self.y0 + margin) / self.res)) + 1
        K = np.full((self.nx, self.ny), -np.inf)
        self._touch_lo = self._touch_hi = None
        if len(samples):
            self._fit_touch(samples)
            ix = np.clip(np.floor((samples[:, 0] - self.x0) / self.res).astype(int), 0, self.nx - 1)
            iy = np.clip(np.floor((samples[:, 1] - self.y0) / self.res).astype(int), 0, self.ny - 1)
            np.maximum.at(K, (ix, iy), samples[:, 2] + self.reach / self.t)
            K = self._spread(K)
        #: highest z (mesh frame) up to which support at each XY cell holds something
        self.K = K

    def _fit_touch(self, samples: np.ndarray, reach: float = 2.0) -> None:
        """Per cell: the lowest and highest needing surface within ``reach``."""
        ix = np.clip(np.floor((samples[:, 0] - self.x0) / self.res).astype(int), 0, self.nx - 1)
        iy = np.clip(np.floor((samples[:, 1] - self.y0) / self.res).astype(int), 0, self.ny - 1)
        lo = np.full((self.nx, self.ny), np.inf)
        hi = np.full((self.nx, self.ny), -np.inf)
        np.minimum.at(lo, (ix, iy), samples[:, 2])
        np.maximum.at(hi, (ix, iy), samples[:, 2])
        r = max(1, int(round(reach / self.res)))
        for _ in range(r):  # grow by one cell (8 neighbours) at a time
            P = np.pad(lo, 1, constant_values=np.inf)
            Q = np.pad(hi, 1, constant_values=-np.inf)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    lo = np.minimum(lo, P[1 + dx:1 + dx + self.nx, 1 + dy:1 + dy + self.ny])
                    hi = np.maximum(hi, Q[1 + dx:1 + dx + self.nx, 1 + dy:1 + dy + self.ny])
        self._touch_lo, self._touch_hi = lo, hi

    def touch(self, x, y, z, below: float = 3.0, above: float = 0.6) -> np.ndarray:
        """True where a surface that needs support is just above (support tops
        under an overhang): within ``below`` mm above the point (or ``above``
        under it) and about 2 mm sideways."""
        x, y, z = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, z)))
        if self._touch_lo is None:
            return np.zeros(x.shape, dtype=bool)
        ix = np.floor((x - self.x0) / self.res).astype(int)
        iy = np.floor((y - self.y0) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        lo = np.full(x.shape, np.inf)
        hi = np.full(x.shape, -np.inf)
        lo[ok], hi[ok] = self._touch_lo[ix[ok], iy[ok]], self._touch_hi[ix[ok], iy[ok]]
        return (z >= lo - below) & (z <= hi + above)

    def _needing_samples(self, tri: np.ndarray, field, threshold_deg: float) -> np.ndarray:
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        c = tri.mean(axis=1)
        gx, gy, gz = (np.broadcast_to(np.asarray(g, dtype=float), (len(tri),)) for g in field.grad(c[:, 0], c[:, 1], c[:, 2]))
        gz = np.maximum(gz, 1e-6)
        sx = n[:, 0] - n[:, 2] * gx / gz
        sy = n[:, 1] - n[:, 2] * gy / gz
        sz = n[:, 2]
        ln = np.sqrt(sx * sx + sy * sy + sz * sz)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos_down = np.where(ln > 1e-12, -sz / ln, -1.0)
        need = cos_down > math.cos(math.radians(threshold_deg))
        need &= tri[:, :, 2].max(axis=1) > self.zmin + 0.05  # lying on the bed (or the raft)
        idx = np.nonzero(need)[0]
        self.faces_needing = int(len(idx))
        out = []
        step = 0.5 * self.res
        bary: dict[int, np.ndarray] = {}
        for k in idx:
            a, b, cc = tri[k]
            edge = max(np.linalg.norm(b - a), np.linalg.norm(cc - b), np.linalg.norm(a - cc))
            m = max(1, int(np.ceil(edge / step)))
            w = bary.get(m)
            if w is None:
                i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
                keep = i + j <= m
                w = np.stack([i[keep], j[keep]], axis=1) / m
                bary[m] = w
            out.append(a + w[:, :1] * (b - a) + w[:, 1:] * (cc - a))
        return np.concatenate(out) if out else np.zeros((0, 3))

    def _spread(self, K: np.ndarray) -> np.ndarray:
        """K(c) = max over cells c' of K0(c') - dist(c, c') / t (8-neighbour chamfer)."""
        d1, d2 = self.res / self.t, self.res * math.sqrt(2.0) / self.t
        floor = self.zmin - 1.0  # below the part's bottom everything is kept anyway
        for _ in range(self.nx + self.ny):
            P = np.pad(K, 1, constant_values=-np.inf)
            N = K.copy()
            for dx, dy, d in ((1, 0, d1), (-1, 0, d1), (0, 1, d1), (0, -1, d1),
                              (1, 1, d2), (1, -1, d2), (-1, 1, d2), (-1, -1, d2)):
                N = np.maximum(N, P[1 + dx:1 + dx + self.nx, 1 + dy:1 + dy + self.ny] - d)
            N[N < floor] = -np.inf
            if np.array_equal(N, K):
                break
            K = N
        return K

    @property
    def empty(self) -> bool:
        return not np.isfinite(self.K).any()

    def needed(self, x, y, z) -> np.ndarray:
        x, y, z = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, z)))
        ix = np.floor((x - self.x0) / self.res).astype(int)
        iy = np.floor((y - self.y0) / self.res).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        k = np.full(x.shape, -np.inf)
        k[ok] = self.K[ix[ok], iy[ok]]
        return (z <= self.zmin + 0.05) | (z <= k + 0.05)

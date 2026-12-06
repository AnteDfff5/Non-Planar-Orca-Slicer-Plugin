"""Rasters: height maps of a mesh (z-buffer), sampling, smoothing, morphology, labels.

A :class:`Grid` maps cell (row j, column i) to the XY point at its centre:
``x = x0 + (i + 0.5) * res``, ``y = y0 + (j + 0.5) * res``. Arrays are indexed
``[j, i]`` (rows are Y).
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np

from .mesh import Mesh

EMPTY = -np.inf


@dataclass(frozen=True)
class Grid:
    x0: float
    y0: float
    res: float
    nx: int
    ny: int

    @staticmethod
    def around(xmin, ymin, xmax, ymax, res, pad=0.0) -> "Grid":
        x0, y0 = xmin - pad, ymin - pad
        nx = max(1, int(np.ceil((xmax + pad - x0) / res)))
        ny = max(1, int(np.ceil((ymax + pad - y0) / res)))
        return Grid(float(x0), float(y0), float(res), nx, ny)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        xs = self.x0 + (np.arange(self.nx) + 0.5) * self.res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * self.res
        return np.meshgrid(xs, ys)

    def to_index(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Fractional (column, row) coordinates where cell centres are integers."""
        fx = (np.asarray(x) - self.x0) / self.res - 0.5
        fy = (np.asarray(y) - self.y0) / self.res - 0.5
        return fx, fy

    def cell_of(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        i = np.floor((np.asarray(x) - self.x0) / self.res).astype(np.int64)
        j = np.floor((np.asarray(y) - self.y0) / self.res).astype(np.int64)
        return np.clip(i, 0, self.nx - 1), np.clip(j, 0, self.ny - 1)


def rasterize(mesh: Mesh, grid: Grid, mode: str = "top", chunk: int = 4096):
    """Z-buffer the mesh onto the grid.

    ``mode="top"`` keeps the highest surface (from upward-facing triangles) and
    ``mode="bottom"`` the lowest (from downward-facing triangles). Returns the
    height array (``-inf``/``+inf`` where empty) and the absolute normal Z of
    the winning triangle (1 = flat, 0 = vertical).
    """
    top = mode == "top"
    normals = mesh.face_normals()
    sel = normals[:, 2] > 1e-9 if top else normals[:, 2] < -1e-9
    faces = mesh.faces[sel]
    nz = np.abs(normals[sel, 2])
    fill = EMPTY if top else np.inf
    H = np.full(grid.ny * grid.nx, fill)
    N = np.zeros(grid.ny * grid.nx)
    if not len(faces):
        return H.reshape(grid.shape), N.reshape(grid.shape)
    v = mesh.vertices
    tri = v[faces]  # (M,3,3)
    # triangle bounding boxes in cell indices
    imin = np.floor((tri[:, :, 0].min(1) - grid.x0) / grid.res - 0.5).astype(np.int64) + 1
    imax = np.floor((tri[:, :, 0].max(1) - grid.x0) / grid.res - 0.5).astype(np.int64)
    jmin = np.floor((tri[:, :, 1].min(1) - grid.y0) / grid.res - 0.5).astype(np.int64) + 1
    jmax = np.floor((tri[:, :, 1].max(1) - grid.y0) / grid.res - 0.5).astype(np.int64)
    imin, jmin = np.maximum(imin, 0), np.maximum(jmin, 0)
    imax, jmax = np.minimum(imax, grid.nx - 1), np.minimum(jmax, grid.ny - 1)
    w = imax - imin + 1
    h = jmax - jmin + 1
    valid = (w > 0) & (h > 0)
    size = np.maximum(w, h)
    # group by bbox size class so the per-chunk candidate grids stay small
    classes = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1 << 30]
    lo = 0
    for hi in classes:
        idx = np.nonzero(valid & (size > lo) & (size <= hi))[0]
        lo = hi
        if not len(idx):
            continue
        if hi > 512:
            for t in idx:  # huge triangles one by one
                _raster_tris(tri[[t]], nz[[t]], imin[[t]], jmin[[t]], int(size[t]), grid, H, N, top)
            continue
        per = max(1, chunk // (hi * hi))
        for s in range(0, len(idx), per):
            part = idx[s : s + per]
            _raster_tris(tri[part], nz[part], imin[part], jmin[part], hi, grid, H, N, top)
    return H.reshape(grid.shape), N.reshape(grid.shape)


def _raster_tris(tri, nz, imin, jmin, S, grid, H, N, top):
    di, dj = np.meshgrid(np.arange(S), np.arange(S))
    ci = imin[:, None] + di.ravel()[None, :]  # (T, S*S)
    cj = jmin[:, None] + dj.ravel()[None, :]
    px = grid.x0 + (ci + 0.5) * grid.res
    py = grid.y0 + (cj + 0.5) * grid.res
    a, b, c = tri[:, 0, :], tri[:, 1, :], tri[:, 2, :]
    v0x, v0y = (b[:, 0] - a[:, 0])[:, None], (b[:, 1] - a[:, 1])[:, None]
    v1x, v1y = (c[:, 0] - a[:, 0])[:, None], (c[:, 1] - a[:, 1])[:, None]
    v2x, v2y = px - a[:, 0][:, None], py - a[:, 1][:, None]
    den = v0x * v1y - v1x * v0y
    den = np.where(np.abs(den) < 1e-18, np.nan, den)
    l1 = (v2x * v1y - v1x * v2y) / den
    l2 = (v0x * v2y - v2x * v0y) / den
    l0 = 1 - l1 - l2
    eps = -1e-9
    inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps) & (ci < grid.nx) & (cj < grid.ny)
    if not inside.any():
        return
    zz = l0 * a[:, 2][:, None] + l1 * b[:, 2][:, None] + l2 * c[:, 2][:, None]
    flat = (cj * grid.nx + ci)[inside]
    zv = zz[inside]
    nzv = np.broadcast_to(nz[:, None], zz.shape)[inside]
    if top:
        np.maximum.at(H, flat, zv)
        won = zv >= H[flat] - 1e-9
    else:
        np.minimum.at(H, flat, zv)
        won = zv <= H[flat] + 1e-9
    N[flat[won]] = nzv[won]


def sample(H: np.ndarray, grid: Grid, x, y, fill: float = np.nan) -> np.ndarray:
    """Bilinear sample with edge clamping. Empty (non-finite) neighbours are
    ignored by renormalising the weights; returns ``fill`` if all are empty."""
    fx, fy = grid.to_index(x, y)
    fx = np.clip(fx, 0, grid.nx - 1)
    fy = np.clip(fy, 0, grid.ny - 1)
    i0 = np.floor(fx).astype(np.int64)
    j0 = np.floor(fy).astype(np.int64)
    i1 = np.minimum(i0 + 1, grid.nx - 1)
    j1 = np.minimum(j0 + 1, grid.ny - 1)
    tx, ty = fx - i0, fy - j0
    acc = np.zeros(np.shape(fx))
    wsum = np.zeros(np.shape(fx))
    for jj, ii, w in ((j0, i0, (1 - tx) * (1 - ty)), (j0, i1, tx * (1 - ty)), (j1, i0, (1 - tx) * ty), (j1, i1, tx * ty)):
        val = H[jj, ii]
        ok = np.isfinite(val)
        acc += np.where(ok, np.where(ok, val, 0.0) * w, 0.0)
        wsum += np.where(ok, w, 0.0)
    out = np.where(wsum > 1e-12, acc / np.maximum(wsum, 1e-12), fill)
    return out


def gaussian_smooth(H: np.ndarray, sigma_cells: float, mask: np.ndarray | None = None) -> np.ndarray:
    """Normalised (masked) separable Gaussian blur; cells outside ``mask`` keep
    their value and do not contribute."""
    if sigma_cells <= 0:
        return H.copy()
    if mask is None:
        mask = np.isfinite(H)
    r = int(np.ceil(3 * sigma_cells))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_cells) ** 2)
    k /= k.sum()
    val = np.where(mask, H, 0.0)
    wgt = mask.astype(float)
    for axis in (0, 1):
        val = _convolve1d(val, k, axis)
        wgt = _convolve1d(wgt, k, axis)
    out = H.copy()
    good = mask & (wgt > 1e-9)
    out[good] = val[good] / wgt[good]
    return out


def _convolve1d(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    ap = np.pad(a, pad, mode="constant")
    out = np.zeros_like(a, dtype=float)
    n = a.shape[axis]
    for t, kv in enumerate(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(t, t + n)
        out += kv * ap[tuple(sl)]
    return out


# ------------------------------------------------------------------ morphology
def max_filter_1d(a: np.ndarray, lo: int, hi: int, axis: int, fill: float = -np.inf) -> np.ndarray:
    """out[k] = max(a[k+lo .. k+hi]) along ``axis`` (inclusive; out of range = fill).

    Sparse-table doubling: O(n log w) numpy vector operations.
    """
    a = np.moveaxis(np.asarray(a, dtype=float), axis, 0)
    n = a.shape[0]
    w = hi - lo + 1
    if w <= 0 or n == 0:
        return np.moveaxis(np.full(a.shape, fill), 0, axis)
    rest = a.shape[1:]
    # P[t] = a[t + lo], so the window of output k is P[k .. k + w - 1]
    P = np.full((n + w,) + rest, fill)
    t0, t1 = max(0, -lo), min(n + w, n - lo)
    if t1 > t0:
        P[t0:t1] = a[t0 + lo : t1 + lo]
    M = P
    width = 1
    while width * 2 <= w:
        # M[k] = max(M[k], M[k + width]) in place (numpy buffers the overlap); the
        # last ``width`` rows keep their values, as if compared with ``fill``
        np.maximum(M[: len(M) - width], M[width:], out=M[: len(M) - width])
        width *= 2
    out = np.maximum(M[:n], M[w - width : w - width + n])
    return np.moveaxis(out, 0, axis)


def max_filter_rect(a: np.ndarray, ilo: int, ihi: int, jlo: int, jhi: int, fill: float = -np.inf) -> np.ndarray:
    """out[j, i] = max(a[j+jlo .. j+jhi, i+ilo .. i+ihi])."""
    t = max_filter_1d(a, ilo, ihi, axis=1, fill=fill)
    return max_filter_1d(t, jlo, jhi, axis=0, fill=fill)


def binary_dilate(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    """Cells within ``radius_cells`` of a set cell (a disc, not a square: a
    square grows and shrinks shapes 41 % more along the diagonals)."""
    r = int(radius_cells)
    if r <= 0:
        return mask.copy()
    m = mask.astype(float)
    out = np.zeros(mask.shape, dtype=bool)
    ny = mask.shape[0]
    rows: dict[int, np.ndarray] = {}
    for dj in range(-r, r + 1):
        half = int(math.floor(math.sqrt((r + 0.5) ** 2 - dj * dj)))
        if half not in rows:
            rows[half] = max_filter_1d(m, -half, half, axis=1, fill=0.0) > 0.5
        row = rows[half]
        # out[j] |= row[j + dj]
        if dj >= 0:
            out[:ny - dj] |= row[dj:]
        else:
            out[-dj:] |= row[:ny + dj]
    return out


def binary_erode(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    if radius_cells <= 0:
        return mask.copy()
    return ~binary_dilate(~mask, radius_cells)


def uf_find(parent: list, a: int) -> int:
    """Union-find: the root of ``a`` (halving the path on the way)."""
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


def label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected component labelling (iterative union-find on runs)."""
    ny, nx = mask.shape
    labels = np.zeros(mask.shape, dtype=np.int64)
    parent = [0]

    def find(a):
        return uf_find(parent, a)

    prev_runs: list[tuple[int, int, int]] = []
    for j in range(ny):
        row = mask[j]
        if not row.any():
            prev_runs = []
            continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        starts = np.nonzero(d == 1)[0]
        ends = np.nonzero(d == -1)[0]
        runs = []
        pi = 0
        for s, e in zip(starts.tolist(), ends.tolist()):
            lab = 0
            while pi < len(prev_runs) and prev_runs[pi][1] <= s:
                pi += 1
            k = pi
            while k < len(prev_runs) and prev_runs[k][0] < e:
                pl = find(prev_runs[k][2])
                if lab == 0:
                    lab = pl
                elif pl != lab:
                    parent[max(pl, lab)] = min(pl, lab)
                    lab = min(pl, lab)
                k += 1
            if lab == 0:
                lab = len(parent)
                parent.append(lab)
            labels[j, s:e] = lab
            runs.append((s, e, lab))
        prev_runs = runs
    # flatten
    roots = np.array([find(i) for i in range(len(parent))], dtype=np.int64)
    _, compact = np.unique(roots, return_inverse=True)  # root 0 (background) -> 0
    out = compact.reshape(-1)[labels]
    return out, int(out.max()) if out.size else 0

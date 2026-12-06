"""Triangle meshes: transforms, edge subdivision, slicing, inside tests.

Coordinates are millimetres. Meshes are expected to be closed and consistently
oriented (what OrcaSlicer hands out after repair); the slicer falls back to a
slower polygonize path when chaining the section fails.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon


def as_multipolygon(geom) -> MultiPolygon:
    """Any shapely geometry -> its polygons as one MultiPolygon (empty if none)."""
    if geom is None or geom.is_empty:
        return MultiPolygon()
    if isinstance(geom, MultiPolygon):
        return geom
    if isinstance(geom, Polygon):
        return MultiPolygon([geom])
    out = []
    for g in getattr(geom, "geoms", []):
        if isinstance(g, Polygon):
            out.append(g)
        elif isinstance(g, MultiPolygon):
            out.extend(g.geoms)
    return MultiPolygon(out)


@dataclass
class Mesh:
    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray  # (M, 3) int64
    #: part id per face when several closed parts were concatenated: parts are
    #: unioned when sliced (as Orca does), not combined even-odd
    face_part: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64).reshape(-1, 3)
        if self.face_part is not None:
            self.face_part = np.asarray(self.face_part, dtype=np.int64).reshape(-1)

    @staticmethod
    def empty() -> "Mesh":
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))

    @staticmethod
    def concat(meshes: list["Mesh"]) -> "Mesh":
        meshes = [m for m in meshes if len(m.faces)]
        if not meshes:
            return Mesh.empty()
        verts, faces, parts, base, pid = [], [], [], 0, 0
        for m in meshes:
            verts.append(m.vertices)
            faces.append(m.faces + base)
            sub = m.face_part if m.face_part is not None else np.zeros(len(m.faces), dtype=np.int64)
            parts.append(sub + pid)
            pid += int(sub.max()) + 1
            base += len(m.vertices)
        fp = np.concatenate(parts) if len(meshes) > 1 or meshes[0].face_part is not None else None
        return Mesh(np.vstack(verts), np.vstack(faces), fp)

    def transformed(self, matrix: np.ndarray) -> "Mesh":
        """Apply a 4x4 affine matrix. Mirroring matrices flip face orientation back."""
        m = np.asarray(matrix, dtype=np.float64)
        faces = self.faces[:, ::-1].copy() if np.linalg.det(m[:3, :3]) < 0 else self.faces
        return Mesh(self.vertices @ m[:3, :3].T + m[:3, 3], faces, self.face_part)

    def translated(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> "Mesh":
        return Mesh(self.vertices + np.array([dx, dy, dz]), self.faces, self.face_part)

    def mapped(self, fn) -> "Mesh":
        """Every vertex through ``fn((N, 3)) -> (N, 3)``; topology is kept."""
        return Mesh(np.asarray(fn(self.vertices.copy()), dtype=np.float64), self.faces, self.face_part)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.vertices):
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def face_normals(self) -> np.ndarray:
        v = self.vertices
        a, b, c = v[self.faces[:, 0]], v[self.faces[:, 1]], v[self.faces[:, 2]]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n, axis=1)
        ln[ln == 0] = 1.0
        return n / ln[:, None]

    def volume(self) -> float:
        v = self.vertices
        a, b, c = v[self.faces[:, 0]], v[self.faces[:, 1]], v[self.faces[:, 2]]
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)

    def subdivided(self, max_edge: float, max_iterations: int = 12) -> "Mesh":
        """Split every edge longer than ``max_edge`` (red/green refinement).

        Shared edges split the same way on both sides, so a closed mesh stays
        closed. Needed before a non-linear vertex map (conical, morphing
        fields): long triangles would not follow the field."""
        verts, faces = self.vertices.copy(), self.faces.copy()
        part = None if self.face_part is None else self.face_part.copy()
        for _ in range(max_iterations):
            e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
            lengths = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1)
            if not len(lengths) or lengths.max() <= max_edge:
                break
            m = len(faces)
            emin, emax = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
            nv = np.int64(len(verts))
            keys = emin * np.int64(max(nv, 1)) + emax
            long_mask = lengths > max_edge
            long_keys, inv_long = np.unique(keys[long_mask], return_inverse=True)
            first = np.zeros(len(long_keys), dtype=np.int64)
            first[inv_long] = np.nonzero(long_mask)[0]
            verts = np.vstack([verts, 0.5 * (verts[emin[first]] + verts[emax[first]])])
            mid = np.full(len(keys), -1, dtype=np.int64)
            mid[long_mask] = nv + inv_long
            m01, m12, m20 = mid[:m], mid[m:2 * m], mid[2 * m:]
            a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
            fpart = part if part is not None else np.zeros(m, dtype=np.int64)
            s01, s12, s20 = m01 >= 0, m12 >= 0, m20 >= 0
            cnt = s01.astype(int) + s12 + s20
            out, fparts = [faces[cnt == 0]], [fpart[cnt == 0]]
            k = cnt == 3  # all three split: 4 triangles
            if k.any():
                out += [np.stack([a[k], m01[k], m20[k]], 1), np.stack([m01[k], b[k], m12[k]], 1),
                        np.stack([m20[k], m12[k], c[k]], 1), np.stack([m01[k], m12[k], m20[k]], 1)]
                fparts += [fpart[k]] * 4
            for sm, p, q, r, mm in ((s01, a, b, c, m01), (s12, b, c, a, m12), (s20, c, a, b, m20)):
                k = (cnt == 1) & sm  # one split: edge (p, q), opposite r
                if k.any():
                    out += [np.stack([p[k], mm[k], r[k]], 1), np.stack([mm[k], q[k], r[k]], 1)]
                    fparts += [fpart[k]] * 2
            for un, p, q, r, mqr_, mrp_ in ((~s01, a, b, c, m12, m20), (~s12, b, c, a, m20, m01),
                                            (~s20, c, a, b, m01, m12)):
                k = (cnt == 2) & un  # two splits: (p, q) unsplit, (q, r) and (r, p) split
                if k.any():
                    mqr, mrp, pk, qk, rk = mqr_[k], mrp_[k], p[k], q[k], r[k]
                    out += [np.stack([mrp, mqr, rk], 1), np.stack([pk, qk, mqr], 1), np.stack([pk, mqr, mrp], 1)]
                    fparts += [fpart[k]] * 3
            faces = np.vstack(out)
            part = np.concatenate(fparts) if self.face_part is not None else None
        return Mesh(verts, faces, part)


# ---------------------------------------------------------------------- slicing
def _loops_to_geometry(loops: list[np.ndarray]) -> MultiPolygon:
    """Closed loops combined even-odd (orientation independent)."""
    polys = []
    for loop in loops:
        if len(loop) < 3:
            continue
        p = Polygon(loop)
        if not p.is_valid:
            p = shapely.make_valid(p)
        if not p.is_empty and p.area > 1e-9:
            polys.append(p)
    if not polys:
        return MultiPolygon()
    polys.sort(key=lambda p: -p.area)
    geom = polys[0]
    for p in polys[1:]:
        geom = geom.symmetric_difference(p)
    return as_multipolygon(geom)


class MeshSlicer:
    """Slices one mesh at many heights; the edge topology is computed once."""

    def __init__(self, mesh: Mesh):
        self.mesh = mesh
        v, f = mesh.vertices, mesh.faces
        self.v, self.f = v, f
        fz = v[:, 2][f]
        self.zmin, self.zmax = fz.min(axis=1), fz.max(axis=1)
        nv = np.int64(max(len(v), 1))
        e = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1)  # (M, 3, 2)
        self.edges = e
        self.edge_keys = np.minimum(e[..., 0], e[..., 1]) * nv + np.maximum(e[..., 0], e[..., 1])

    def slice(self, z: float) -> MultiPolygon:
        v = self.v
        sel = np.nonzero((self.zmin <= z) & (self.zmax > z))[0]
        if not len(sel):
            return MultiPolygon()
        above = v[:, 2] > z  # vertices exactly on the plane count as below
        e = self.edges[sel]
        ab = above[e]
        crossing = ab[..., 0] != ab[..., 1]
        ok = crossing.sum(axis=1) == 2  # a triangle with mixed sides has two crossing edges
        sel, e, crossing, ab = sel[ok], e[ok], crossing[ok], ab[ok]
        if not len(sel):
            return MultiPolygon()
        keys = self.edge_keys[sel]
        # orientation from topology, not geometry (robust with vertices on the plane):
        # the contour (solid on its left) runs from the edge going above -> below to the
        # edge going below -> above, walking the outward-facing triangle's edges in order
        i_down = np.argmax(crossing & ab[..., 0] & ~ab[..., 1], axis=1)
        i_up = np.argmax(crossing & ~ab[..., 0] & ab[..., 1], axis=1)
        rows = np.arange(len(sel))

        def edge_point(i_edge):
            ce = e[rows, i_edge]
            pa, pb = v[ce[:, 0]], v[ce[:, 1]]
            dz = pb[:, 2] - pa[:, 2]
            t = (z - pa[:, 2]) / np.where(dz == 0, 1e-30, dz)
            return pa[:, :2] + (pb[:, :2] - pa[:, :2]) * t[:, None]

        start_p, end_p = edge_point(i_down), edge_point(i_up)
        start_k, end_k = keys[rows, i_down], keys[rows, i_up]
        fp = self.mesh.face_part
        if fp is None:
            return self._loops(start_k, end_k, start_p, end_p)
        part_of = fp[sel]  # several parts: even-odd inside each, union between them
        geoms = []
        for pid in np.unique(part_of):
            m = part_of == pid
            g = self._loops(start_k[m], end_k[m], start_p[m], end_p[m])
            if not g.is_empty:
                geoms.append(g)
        if not geoms:
            return MultiPolygon()
        return as_multipolygon(shapely.union_all(geoms) if len(geoms) > 1 else geoms[0])

    def _loops(self, start_k, end_k, start_p, end_p) -> MultiPolygon:
        loops = _chain(start_k, end_k, start_p)
        if loops is None:  # non-manifold or open: let shapely piece it together
            lines = shapely.linestrings(np.stack([start_p, end_p], axis=1))
            polys = list(shapely.polygonize([shapely.line_merge(shapely.union_all(lines))]).geoms)
            return _loops_to_geometry([np.asarray(p.exterior.coords) for p in polys])
        return _loops_to_geometry(loops)


def _chain(start_k, end_k, start_p):
    nxt = {}
    for i, (s, en) in enumerate(zip(start_k.tolist(), end_k.tolist())):
        if s in nxt:
            return None
        nxt[s] = (en, i)
    loops, seen = [], set()
    for s0 in list(nxt):
        if s0 in seen:
            continue
        idx, s = [], s0
        while True:
            if s in seen:
                if s != s0:
                    return None
                break
            seen.add(s)
            item = nxt.get(s)
            if item is None:
                return None
            s, i = item
            idx.append(i)
        loops.append(start_p[idx])
    return loops


def rotation_to_z(normal) -> np.ndarray:
    """3x3 rotation R with R @ normal == +Z."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    c = float(n[2])
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(n, [0.0, 0.0, 1.0])
    s = np.linalg.norm(axis)
    axis /= s
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


class PlaneSectioner:
    """Sections of a mesh by parallel planes ``n . p = d`` (``n_z > 0``), in XY.

    Such a plane is a graph over XY, so its section projects to XY without
    overlap: exactly the footprint of the material on that tilted layer."""

    def __init__(self, mesh: Mesh, normal):
        n = np.asarray(normal, dtype=np.float64)
        n = n / np.linalg.norm(n)
        if n[2] <= 1e-6:
            raise ValueError("layer planes must not be vertical or face downwards")
        self.n = n
        self.R = rotation_to_z(n)
        m = np.eye(4)
        m[:3, :3] = self.R
        self.slicer = MeshSlicer(mesh.transformed(m))

    def section(self, d: float) -> MultiPolygon:
        geom = self.slicer.slice(d)
        if geom.is_empty:
            return geom
        Rt = self.R.T

        def back(coords):
            u, w = coords[:, 0], coords[:, 1]
            return np.stack([Rt[0, 0] * u + Rt[0, 1] * w + Rt[0, 2] * d, Rt[1, 0] * u + Rt[1, 1] * w + Rt[1, 2] * d], 1)

        return as_multipolygon(shapely.make_valid(shapely.transform(geom, back)))


# ------------------------------------------------------------------ inside tests
class SolidColumns:
    """Which points are inside a closed mesh, by vertical rays.

    For each ``res`` column of an XY grid the heights where a vertical ray
    crosses the surface are kept, in one sorted array; a point is inside when
    an odd number of them lie above it. Built and queried with array
    operations (a 90 000 triangle part in well under a second)."""

    def __init__(self, mesh: Mesh, res: float = 0.5):
        self.res = res
        v, f = mesh.vertices, mesh.faces
        lo, hi = mesh.bounds
        self.x0, self.y0 = float(lo[0]) - res, float(lo[1]) - res
        self.nx = int(np.ceil((hi[0] - self.x0) / res)) + 2
        self.ny = int(np.ceil((hi[1] - self.y0) / res)) + 2
        jx, jy = 0.0137 * res, 0.0291 * res  # off the grid lines: rays rarely hit an edge exactly
        self.zlo, self.span = float(lo[2]) - 1.0, float(hi[2] - lo[2]) + 2.0
        tri = v[f] if len(f) else np.zeros((0, 3, 3))
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        keep = np.abs(d) >= 1e-12  # vertical faces: no vertical ray crosses them
        a, b, c, d = a[keep], b[keep], c[keep], d[keep]
        xs, ys = np.stack([a[:, 0], b[:, 0], c[:, 0]], 1), np.stack([a[:, 1], b[:, 1], c[:, 1]], 1)
        i0 = np.floor((xs.min(1) - self.x0 - jx) / res).astype(np.int64)
        i1 = np.floor((xs.max(1) - self.x0 - jx) / res).astype(np.int64)
        j0 = np.floor((ys.min(1) - self.y0 - jy) / res).astype(np.int64)
        j1 = np.floor((ys.max(1) - self.y0 - jy) / res).astype(np.int64)
        wi, wj = np.maximum(i1 - i0 + 1, 0), np.maximum(j1 - j0 + 1, 0)
        cnt = wi * wj
        keys, zs = np.zeros(0, dtype=np.int64), np.zeros(0)
        if cnt.sum() > 0:
            t = np.repeat(np.arange(len(cnt)), cnt)  # one row per (triangle, candidate column)
            local = np.arange(len(t)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            ii, jj = i0[t] + local // wj[t], j0[t] + local % wj[t]
            px, py = self.x0 + (ii + 0.5) * res + jx, self.y0 + (jj + 0.5) * res + jy
            A, B, C, D = a[t], b[t], c[t], d[t]
            l1 = ((B[:, 0] - px) * (C[:, 1] - py) - (C[:, 0] - px) * (B[:, 1] - py)) / D
            l2 = ((C[:, 0] - px) * (A[:, 1] - py) - (A[:, 0] - px) * (C[:, 1] - py)) / D
            l3 = 1.0 - l1 - l2
            ok = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            keys = (ii * self.ny + jj)[ok]
            zs = (l1 * A[:, 2] + l2 * B[:, 2] + l3 * C[:, 2])[ok]
        vals = keys.astype(float) * self.span + np.clip(zs - self.zlo, 0.0, self.span - 1e-9)
        self._vals = np.sort(vals, kind="stable")  # column-major, then height

    def _columns(self, x, y):
        i = np.floor((x - self.x0) / self.res).astype(np.int64)
        j = np.floor((y - self.y0) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return ok, (i * self.ny + j).astype(float)

    def inside(self, x, y, z) -> np.ndarray:
        x, y, z = (np.atleast_1d(np.asarray(t, dtype=float)) for t in (x, y, z))
        out = np.zeros(len(x), dtype=bool)
        ok, key = self._columns(x, y)
        if not ok.any() or not len(self._vals):
            return out
        key = key[ok]
        end = np.searchsorted(self._vals, (key + 1.0) * self.span, side="left")
        at = np.searchsorted(self._vals, key * self.span + np.clip(z[ok] - self.zlo, 0.0, self.span - 1e-9), side="right")
        out[ok] = (end - at) % 2 == 1
        return out

    def gap(self, x, y, z, reach: int = 1) -> np.ndarray:
        """Vertical distance from each point to the part (0 inside), over its
        column and the ``reach`` columns around it; inf where none has any."""
        x, y, z = (np.atleast_1d(np.asarray(t, dtype=float)) for t in (x, y, z))
        best = np.full(len(x), np.inf)
        if not len(self._vals):
            return best
        zr = z - self.zlo
        zc = np.clip(zr, 0.0, self.span - 1e-9)
        for di in range(-reach, reach + 1):
            for dj in range(-reach, reach + 1):
                ok, key = self._columns(x + di * self.res, y + dj * self.res)
                if not ok.any():
                    continue
                key = key[ok]
                beg = np.searchsorted(self._vals, key * self.span, side="left")
                end = np.searchsorted(self._vals, (key + 1.0) * self.span, side="left")
                at = np.searchsorted(self._vals, key * self.span + zc[ok], side="right")
                d = np.full(len(key), np.inf)
                inside = (end - at) % 2 == 1
                d[inside & (end > beg)] = 0.0
                up = ~inside & (at < end)
                d[up] = self._vals[np.minimum(at, len(self._vals) - 1)][up] - key[up] * self.span - zr[ok][up]
                dn = ~inside & (at > beg)
                below = zr[ok][dn] - (self._vals[np.maximum(at - 1, 0)][dn] - key[dn] * self.span)
                d[dn] = np.minimum(d[dn], below)
                best[ok] = np.minimum(best[ok], d)
        return best


# ------------------------------------------------------------------ test shapes
def make_box(size=(10.0, 10.0, 10.0), origin=(0.0, 0.0, 0.0)) -> Mesh:
    sx, sy, sz = size
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
                 dtype=float) * [sx, sy, sz] + list(origin)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return Mesh(v, f)


def make_dome(radius=20.0, height=8.0, base=3.0, segments=64, rings=24, center=(0.0, 0.0)) -> Mesh:
    """A cylinder of height ``base`` topped by a spherical cap of ``height``."""
    cx, cy = center
    rc = (radius ** 2 + height ** 2) / (2 * height)  # the cap's sphere radius
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    verts = [[cx + radius * np.cos(a), cy + radius * np.sin(a), 0.0] for a in ang]
    for i in range(rings):  # cap rings from the rim inwards
        r = radius * (1 - i / rings)
        z = base + height - rc + np.sqrt(max(rc ** 2 - r ** 2, 0.0))
        verts += [[cx + r * np.cos(a), cy + r * np.sin(a), z] for a in ang]
    verts += [[cx, cy, base + height], [cx, cy, 0.0]]
    apex, bottom, s = len(verts) - 2, len(verts) - 1, segments
    faces = []
    for j in range(s):
        a0, a1, b0, b1 = j, (j + 1) % s, s + j, s + (j + 1) % s
        faces += [[a0, a1, b1], [a0, b1, b0]]
    for i in range(rings - 1):
        for j in range(s):
            a0, a1 = s * (1 + i) + j, s * (1 + i) + (j + 1) % s
            b0, b1 = s * (2 + i) + j, s * (2 + i) + (j + 1) % s
            faces += [[a0, a1, b1], [a0, b1, b0]]
    last = s * rings
    for j in range(s):
        faces += [[last + j, last + (j + 1) % s, apex], [bottom, (j + 1) % s, j]]
    return Mesh(np.array(verts), np.array(faces))


def make_cylinder(radius=10.0, height=20.0, segments=64, center=(0.0, 0.0)) -> Mesh:
    cx, cy = center
    ang = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    bot = np.stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang), np.zeros(segments)], 1)
    verts = np.vstack([bot, bot + [0, 0, height], [[cx, cy, 0.0], [cx, cy, height]]])
    s, faces = segments, []
    for j in range(s):
        a0, a1 = j, (j + 1) % s
        faces += [[a0, a1, s + a1], [a0, s + a1, s + a0], [2 * s, a1, a0], [2 * s + 1, s + a0, s + a1]]
    return Mesh(verts, np.array(faces))

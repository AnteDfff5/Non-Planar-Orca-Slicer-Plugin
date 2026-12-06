"""Cut-plane segments: a planar base plus tilted segments above cut planes.

Everything above a cut plane (inside its footprint) is a *segment*, printed
in its own tilted layers once the material it rests on is printed. Segments
nest: a plane whose origin lies in another segment is its child, and of two
crossing sibling planes the one the wedge above both rests on most carries
it (Unlayered Slicer's rule, read for ideas only).

Stock Orca makes layers only up to the part's real height, but a segment has
to wait for the material under its whole cut face, so in layer space the
part is taller than it is. Everything above ``z0`` is compressed by ``c``
(layers ``1 / c`` times thicker) to fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely import contains_xy
from shapely.geometry import Polygon

from .fields import Field
from .geometry.mesh import Mesh, MeshSlicer, PlaneSectioner, SolidColumns, as_multipolygon


@dataclass
class Segment:
    """Material above a cut plane, printed in its own layers.

    ``origin`` / ``normal`` define the plane (normal into the segment,
    ``normal[2] > 0``); ``footprint`` (an XY polygon) bounds the cut, so one
    branch can be cut alone; ``None`` is unbounded. ``build`` is the normal
    of the segment's layers (Unlayered's per-part build direction); ``None``
    prints layers parallel to the cut. With another direction the first layer
    starts at the segment's lowest point along ``build`` (``lift``) and each
    layer is clipped to the cut plane. ``phi0`` (where its layers start),
    ``scale`` (phi per mm) and ``lift`` are set by :meth:`SegmentField.fit`."""

    origin: tuple[float, float, float]
    normal: tuple[float, float, float]
    footprint: Polygon | None = None
    phi0: float = 0.0
    parent: int = -1  # the enclosing segment (-1: the base)
    name: str = ""
    scale: float = 1.0
    build: tuple[float, float, float] | None = None
    lift: float = 0.0

    def __post_init__(self):
        n = np.asarray(self.normal, dtype=float)
        n = n / np.linalg.norm(n)
        if n[2] <= 0.05:
            raise ValueError(f"cut plane {self.name!r}: the normal must point up (tilt under about 87 deg)")
        self.normal = tuple(n.tolist())
        self.origin = tuple(float(t) for t in self.origin)
        if self.build is not None:
            b = np.asarray(self.build, dtype=float)
            b = b / np.linalg.norm(b)
            if b[2] <= 0.05:
                raise ValueError(f"segment {self.name!r}: the build direction must point up (tilt under about 87 deg)")
            if float(np.dot(b, n)) <= 0.05:
                raise ValueError(f"segment {self.name!r}: the build direction must point away from its cut plane")
            self.build = None if float(np.dot(b, n)) > 1 - 1e-12 else tuple(b.tolist())

    @property
    def layer_normal(self) -> tuple[float, float, float]:
        return self.build if self.build is not None else self.normal

    @property
    def tilt_deg(self) -> float:
        """Tilt of the segment's layers from horizontal."""
        return float(np.degrees(np.arccos(self.layer_normal[2])))

    @property
    def cut_tilt_deg(self) -> float:
        """Tilt of the cut plane from horizontal."""
        return float(np.degrees(np.arccos(self.normal[2])))

    def signed(self, x, y, z):
        """Signed distance above the cut plane."""
        nx, ny, nz = self.normal
        ox, oy, oz = self.origin
        return nx * (np.asarray(x) - ox) + ny * (np.asarray(y) - oy) + nz * (np.asarray(z) - oz)

    def plane_z(self, x, y):
        """Height of the cut plane over (x, y)."""
        nx, ny, nz = self.normal
        ox, oy, oz = self.origin
        return oz - (nx * (np.asarray(x, dtype=float) - ox) + ny * (np.asarray(y, dtype=float) - oy)) / nz

    def layer_signed(self, x, y, z):
        lx, ly, lz = self.layer_normal
        ox, oy, oz = self.origin
        return lx * (np.asarray(x) - ox) + ly * (np.asarray(y) - oy) + lz * (np.asarray(z) - oz)

    def phi(self, x, y, z):
        return self.phi0 + self.scale * (self.layer_signed(x, y, z) + self.lift) / self.layer_normal[2]

    def z_of(self, x, y, phi):
        lx, ly, lz = self.layer_normal
        ox, oy, oz = self.origin
        return oz + ((np.asarray(phi, dtype=float) - self.phi0) / self.scale * lz - self.lift
                     - lx * (np.asarray(x) - ox) - ly * (np.asarray(y) - oy)) / lz

    def layer_plane(self, phi: float) -> tuple[float, float, float]:
        """Layer ``phi`` as ``z = a + b x + c y``."""
        nx, ny, nz = self.layer_normal
        ox, oy, oz = self.origin
        return oz + ((phi - self.phi0) / self.scale * nz - self.lift + nx * ox + ny * oy) / nz, -nx / nz, -ny / nz

    def plane_offset(self, phi: float) -> float:
        """``d`` of layer ``phi`` as the plane ``L . p = d`` (``L``: the layer normal)."""
        L = self.layer_normal
        return float(np.dot(L, self.origin) + (phi - self.phi0) / self.scale * L[2] - self.lift)

    def in_footprint(self, x, y):
        if self.footprint is None:
            return np.ones(np.shape(x), dtype=bool)
        return contains_xy(self.footprint, np.asarray(x, dtype=float), np.asarray(y, dtype=float))


@dataclass
class SegmentField(Field):
    """Piecewise-planar field: a planar base plus tilted segments above cut planes."""

    segments: list[Segment] = field(default_factory=list)
    eps: float = 1e-6
    #: the part's solid, with two or more segments: of owners whose layer points
    #: share one XY, the one in the part wins (sibling regions are open upwards)
    solid: object = field(default=None, repr=False, compare=False)
    #: layers above z0 are compressed by c (1/c times thicker) to fit Orca's layer count
    z0: float = math.inf
    c: float = 1.0

    nonlinear = False

    # ----------------------------------------------------------- base layers
    def base_phi(self, z):
        z = np.asarray(z, dtype=float)
        if not math.isfinite(self.z0):
            return z.copy()
        return np.where(z > self.z0, self.z0 + self.c * (z - self.z0), z)

    def base_z(self, phi):
        phi = np.asarray(phi, dtype=float)
        if not math.isfinite(self.z0):
            return phi.copy()
        return np.where(phi > self.z0, self.z0 + (phi - self.z0) / self.c, phi)

    def tilt_deg(self) -> float:
        return max((s.tilt_deg for s in self.segments), default=0.0)

    def _order(self) -> list[int]:
        """Segments parents first."""
        def depth(k):
            d = 0
            while self.segments[k].parent >= 0:
                k, d = self.segments[k].parent, d + 1
            return d
        return sorted(range(len(self.segments)), key=depth)

    def _chain(self, k: int) -> list[int]:
        """k and its ancestors."""
        out = []
        while k >= 0:
            out.append(k)
            k = self.segments[k].parent
        return out

    def _subtree(self, k: int) -> list[int]:
        out, todo = [], [k]
        while todo:
            j = todo.pop()
            out.append(j)
            todo.extend(i for i, sg in enumerate(self.segments) if sg.parent == j)
        return out

    # ------------------------------------------------------------- real space
    def membership(self, x, y, z) -> np.ndarray:
        """Index of the segment owning each real point (-1: the base)."""
        x, y, z = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, z)))
        owner = np.full(x.shape, -1, dtype=np.int64)
        for k in self._order():  # a child is only reached through its parent
            seg = self.segments[k]
            inside = (seg.signed(x, y, z) > self.eps) & seg.in_footprint(x, y) & (owner == seg.parent)
            owner = np.where(inside, k, owner)
        return owner

    def phi(self, x, y, z):
        x, y, z = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, z)))
        owner = self.membership(x, y, z)
        out = np.array(self.base_phi(z), dtype=float)
        for k, seg in enumerate(self.segments):
            m = owner == k
            if m.any():
                out[m] = seg.phi(x[m], y[m], z[m])
        return out

    def grad(self, x, y, z):
        x, y, z = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, z)))
        owner = self.membership(x, y, z)
        gx, gy = np.zeros(x.shape), np.zeros(x.shape)
        gz = np.where(z > self.z0, self.c, 1.0)
        for k, seg in enumerate(self.segments):
            m = owner == k
            nx, ny, nz = seg.layer_normal
            gx[m], gy[m], gz[m] = seg.scale * nx / nz, seg.scale * ny / nz, seg.scale
        return gx, gy, gz

    # ------------------------------------------------------------ layer space
    def z_of(self, x, y, phi, phi_own=None, **_):
        """Real height of layer ``phi`` over (x, y): the owner as the slicer
        decides it (:meth:`owner_of_layer`). ``phi_own`` is the value the
        point's outline was sliced at (the middle of its layer), when it
        differs from ``phi`` (the layer's top, where moves are placed): in the
        layer where a segment starts, the top is past ``phi0`` but the outline
        is still the base's."""
        x, y, phi = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, phi)))
        own = phi if phi_own is None else np.broadcast_to(np.asarray(phi_own, dtype=float), phi.shape)
        owner = self.owner_of_layer(x, y, own)
        z = np.array(self.base_z(phi), dtype=float)
        for k, seg in enumerate(self.segments):
            m = owner == k
            if m.any():
                z[m] = seg.z_of(x[m], y[m], phi[m])
        return z

    def owner_of_layer(self, x, y, phi, near: float = 0.5) -> np.ndarray:
        """Who prints point (x, y) of layer ``phi``, by the slicer's rule.

        Segment k when it has started, its layer point is above its own plane
        and every ancestor's (on k's layer), inside the footprints and not in
        a child's region; the base when below every first-level cut. Deepest
        wins. When nobody qualifies, the base, unless one misses by less than
        ``near`` mm (rounding at a boundary): then the one that misses least."""
        x, y, phi = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, phi)))
        shape = x.shape
        x, y, phi = x.ravel(), y.ravel(), phi.ravel()
        n = len(self.segments)
        foot = [sg.in_footprint(x, y) for sg in self.segments]
        kids: dict[int, list[int]] = {k: [] for k in range(-1, n)}
        for c, sg in enumerate(self.segments):
            kids[sg.parent].append(c)
        owner = np.full(x.shape, -1, dtype=np.int64)
        best = np.full(x.shape, -np.inf)
        found = np.zeros(x.shape, dtype=bool)
        nvalid = np.zeros(x.shape, dtype=np.int64)
        cands = []
        for k in [-1] + self._order():
            if k < 0:
                z = np.array(self.base_z(phi), dtype=float)
                m = np.full(x.shape, np.inf)
            else:
                sg = self.segments[k]
                z = sg.z_of(x, y, phi)
                m = np.where((phi >= sg.phi0 - self.eps) & foot[k], sg.signed(x, y, z), -np.inf)
                for a in self._chain(sg.parent):
                    m = np.minimum(m, np.where(foot[a], self.segments[a].signed(x, y, z), -np.inf))
            for c in kids[k]:
                m = np.minimum(m, np.where(foot[c], -self.segments[c].signed(x, y, z), np.inf))
            valid = m > -1e-6
            take = valid | (~found & (m > best))
            if self.solid is not None:
                cands.append((k, z, valid))
                nvalid += valid
            owner = np.where(take, k, owner)
            best = np.where(take, m, best)
            found |= valid
        owner = np.where(~found & (best < -near), -1, owner)
        amb = np.nonzero(nvalid >= 2)[0] if self.solid is not None else np.zeros(0, dtype=int)
        if len(amb):  # several owners fit one XY: the one whose point is in the part wins
            pick, dist = owner[amb].copy(), np.full(len(amb), np.inf)
            for k, z, valid in cands:
                v = valid[amb]
                if not v.any():
                    continue
                d = np.full(len(amb), np.inf)
                d[v] = self.solid.gap(x[amb][v], y[amb][v], z[amb][v])
                better = v & (d <= dist + 1e-3)  # a tie: the deeper one
                pick = np.where(better, k, pick)
                dist = np.where(better, np.minimum(d, dist), dist)
            owner[amb] = pick
        return owner.reshape(shape)

    # ------------------------------------------------------------------- fit
    def fit(self, mesh: Mesh, top: float | None = None, max_thickness_ratio: float = 1.6,
            prefer_ratio: float | None = None, stretch_from: float = 1.0) -> "SegmentField":
        """Set each segment's start, and the compression above the lowest cut
        when the layer-space part would be taller than ``top`` (its real height).

        When compressing only above the lowest cut needs more than
        ``prefer_ratio``, the stretch is spread over the whole part from
        ``stretch_from`` up (a 45 deg plane through an L-part: 2.1x above the
        cut, 1.6x spread). Raises ``ValueError`` past ``max_thickness_ratio``."""
        top = float(mesh.bounds[1][2]) if top is None else float(top)
        faces, z_low = {}, math.inf
        for k, seg in enumerate(self.segments):
            sec = cut_face(mesh, seg)
            if sec is None or sec.is_empty:
                faces[k] = None
                continue
            xs, ys = _face_samples(sec, self.segments, k)
            zs = seg.plane_z(xs, ys)
            faces[k] = (xs, ys, zs)
            z_low = min(z_low, float(zs.min()))
        self.z0, self.c = z_low, 1.0
        self._fit_lift(mesh, faces)
        self._fit_phi0(faces)
        v = mesh.vertices
        if len(v) and self.segments and math.isfinite(self.z0):
            raw_max = float(np.max(self.phi(v[:, 0], v[:, 1], v[:, 2])))
            if raw_max > top + 1e-6:
                self.c = max(top - self.z0, 1e-6) / max(raw_max - self.z0, 1e-6)
                prefer = max_thickness_ratio if prefer_ratio is None else prefer_ratio
                z_s = min(self.z0, float(stretch_from))
                if self.c < 1.0 / prefer - 1e-9 and z_s < self.z0 - 1e-9:
                    self.z0 = z_s
                    self.c = max(top - z_s, 1e-6) / max(raw_max - z_s, 1e-6)
                if self.c < 1.0 / max_thickness_ratio:
                    raise ValueError(
                        f"the tilted segments need {1 / self.c:.2f}x thicker layers to fit the part's layer stack "
                        f"(limit {max_thickness_ratio:.2f}x; the lowest cut starts at {max(0.0, self.z0):.1f} mm of "
                        f"{top:.1f} mm); lower the cuts or tilt them less")
                self._fit_phi0(faces)
        return self

    def _fit_lift(self, mesh: Mesh, faces) -> None:
        """Start a segment with its own build direction at its lowest point
        along it (cut face and every vertex it owns)."""
        v = mesh.vertices
        owner = self.membership(v[:, 0], v[:, 1], v[:, 2]) if len(v) else np.zeros(0, dtype=np.int64)
        for k, seg in enumerate(self.segments):
            seg.lift = 0.0
            if seg.build is None:
                continue
            vals = []
            if faces.get(k) is not None:
                vals.append(seg.layer_signed(*faces[k]))
            if (owner == k).any():
                vals.append(seg.layer_signed(v[owner == k, 0], v[owner == k, 1], v[owner == k, 2]))
            if vals:
                seg.lift = -float(np.min(np.concatenate(vals)))

    def _fit_phi0(self, faces) -> None:
        """A segment starts once the material it rests on is printed: the
        highest layer value, in the field of whoever owns it, of the material
        just under its underside (its own face or an ancestor's, where the
        material just above is the segment's). That owner may be the parent,
        the base or a crossing segment that starts later itself: repeat until
        nothing changes."""
        e = 0.02
        probes = {}
        for q, face in faces.items():
            if face is None:
                continue
            xs, ys, zs = face
            nx, ny, nz = self.segments[q].normal
            probes[q] = (xs, ys, zs, self.membership(xs + e * nx, ys + e * ny, zs + e * nz),
                         self.membership(xs - e * nx, ys - e * ny, zs - e * nz))
        rest = {}
        for k, seg in enumerate(self.segments):
            seg.scale = self.c
            sub = self._subtree(k)
            got = []
            for q in self._chain(k):
                if q in probes:
                    xs, ys, zs, up, dn = probes[q]
                    keep = np.isin(up, sub) & ~np.isin(dn, sub)
                    if keep.any():
                        got.append((xs[keep], ys[keep], zs[keep], dn[keep]))
            if not got and k in probes:
                xs, ys, zs, _up, dn = probes[k]
                keep = ~np.isin(dn, sub)
                if keep.any():
                    got.append((xs[keep], ys[keep], zs[keep], dn[keep]))
            if got:
                rest[k] = tuple(np.concatenate([g[i] for g in got]) for i in range(4))
        for _ in range(len(self.segments) + 2):
            changed = False
            for k in self._order():
                seg = self.segments[k]
                if k not in rest:
                    new = float(self.base_phi(seg.origin[2]))
                else:
                    xs, ys, zs, dn = rest[k]
                    vals = np.array(self.base_phi(zs), dtype=float)
                    for j in set(dn.tolist()):
                        if j >= 0:
                            m = dn == j
                            vals[m] = self.segments[j].phi(xs[m], ys[m], zs[m])
                    new = float(np.max(vals))
                if abs(new - seg.phi0) > 1e-9:
                    seg.phi0, changed = new, True
            if not changed:
                break

    def slicer(self, mesh: Mesh, max_edge: float = 1.0) -> "SegmentSlicer":
        return SegmentSlicer(self, mesh)

    def lowest_cut(self, mesh: Mesh) -> float:
        """Lowest point of any cut plane over the part (where layers stop being Orca's flat ones)."""
        v, lows = mesh.vertices, []
        for seg in self.segments:
            zp = seg.plane_z(v[:, 0], v[:, 1])
            if seg.footprint is not None:
                inside = contains_xy(seg.footprint, v[:, 0], v[:, 1])
                zp = zp[inside] if inside.any() else zp
            lows.append(float(np.min(zp)))
        return min(lows) if lows else math.inf


def build_segment_field(cuts: list[Segment], mesh: Mesh, top: float | None = None, max_thickness_ratio: float = 1.6,
                        prefer_ratio: float | None = None) -> SegmentField:
    """Nest cut planes and fit them. A cut whose origin lies above another cut
    is its child; of two siblings whose regions overlap inside the part
    (crossing planes) one becomes the other's child (both would print the
    material above both, each in its own layers: a 56 mm plough)."""
    fld = SegmentField([])
    for seg in sorted(cuts, key=lambda s: s.origin[2]):
        ox, oy, oz = seg.origin
        seg.parent = int(fld.membership(np.array([ox]), np.array([oy]), np.array([oz]))[0]) if fld.segments else -1
        fld.segments.append(seg)
    if len(fld.segments) >= 2 and len(mesh.vertices):
        lo, hi = mesh.bounds
        fld.solid = SolidColumns(mesh, res=max(float(np.max(hi[:2] - lo[:2])) / 200.0, 0.25))
        _nest_overlapping_siblings(fld, mesh)
    return fld.fit(mesh, top=top, max_thickness_ratio=max_thickness_ratio, prefer_ratio=prefer_ratio)


def _nest_overlapping_siblings(fld: SegmentField, mesh: Mesh, min_share: float = 0.002) -> None:
    lo, hi = mesh.bounds
    axes = [np.linspace(lo[k], hi[k], 30)[1:-1] for k in range(3)]  # inside the part on a 28^3 grid
    G = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = np.vstack([G[fld.solid.inside(G[:, 0], G[:, 1], G[:, 2])], mesh.vertices])
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    def above(k):
        sg = fld.segments[k]
        return (sg.signed(x, y, z) > 1e-6) & sg.in_footprint(x, y)

    def seat(i, j, both):
        """Of two crossing planes, the one that is the lower edge of the wedge
        above both over more of its footprint carries it (it becomes the
        child); a near tie goes to the higher cut."""
        cells = np.unique(np.round(np.stack([x[both], y[both]], axis=1) / 0.5).astype(np.int64), axis=0) * 0.5
        zi, zj = fld.segments[i].plane_z(cells[:, 0], cells[:, 1]), fld.segments[j].plane_z(cells[:, 0], cells[:, 1])
        ci, cj = int(np.sum(zi > zj + 1e-9)), int(np.sum(zj > zi + 1e-9))
        if ci > 1.15 * cj + 1:
            return i
        if cj > 1.15 * ci + 1:
            return j
        return i if fld.segments[i].origin[2] > fld.segments[j].origin[2] else j

    for _ in range(len(fld.segments) ** 2):
        changed = False
        order = sorted(range(len(fld.segments)), key=lambda k: fld.segments[k].origin[2])
        for a_i, i in enumerate(order):
            for j in order[a_i + 1:]:
                if fld.segments[i].parent != fld.segments[j].parent:
                    continue
                both = above(i) & above(j)
                if both.sum() <= max(3, min_share * len(pts)) or i in fld._chain(j) or j in fld._chain(i):
                    continue
                child = seat(i, j, both)
                fld.segments[child].parent = j if child == i else i
                changed = True
        if not changed:
            break


def _face_samples(sec, segs: list, k: int, step: float = 0.5, max_grid: int = 6000):
    """XY points of cut face ``sec``: its outline, a grid inside it, and both
    sides of every line where another plane crosses it (who owns the material
    under the face changes there, and the highest layer can be on it)."""
    pts = []
    for p in getattr(sec, "geoms", [sec]):
        if hasattr(p, "exterior"):
            for ring in (p.exterior, *p.interiors):
                pts.append(np.asarray(shapely.segmentize(ring, step).coords)[:, :2])
    x0, y0, x1, y1 = sec.bounds
    h = max(0.3, min(1.0, math.sqrt(max(sec.area, 1e-9) / max_grid)))
    gx, gy = np.meshgrid(np.arange(x0 + 0.5 * h, x1, h), np.arange(y0 + 0.5 * h, y1, h))
    inner = [np.stack([gx.ravel(), gy.ravel()], axis=1)]
    nx, ny, nz = segs[k].normal
    ox, oy, oz = segs[k].origin
    a, b, c = oz + (nx * ox + ny * oy) / nz, -nx / nz, -ny / nz  # plane k: z = a + b x + c y
    span = math.hypot(x1 - x0, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    for j, o in enumerate(segs):
        if j == k:
            continue
        mx, my, mz = o.normal
        px, py, pz = o.origin
        A, B, C = -mx * px - my * py + mz * (a - pz), mx + mz * b, my + mz * c  # plane j on plane k
        L = math.hypot(B, C)
        if L < 1e-9:
            continue
        ux, uy = B / L, C / L
        d = -(A + B * cx + C * cy) / L
        if abs(d) > span:
            continue
        t = np.arange(-span, span + step, 0.25)
        for off in (-0.01, 0.01):
            inner.append(np.stack([cx + (d + off) * ux - t * uy, cy + (d + off) * uy + t * ux], axis=1))
    inner = np.concatenate(inner)
    inner = inner[contains_xy(sec, inner[:, 0], inner[:, 1])]
    P = np.concatenate(pts + [inner]) if pts else inner
    return P[:, 0].copy(), P[:, 1].copy()


def cut_face(mesh: Mesh, seg: Segment):
    """The part's section by the cut plane, in XY (inside the footprint)."""
    sec = PlaneSectioner(mesh, seg.normal).section(float(np.dot(seg.normal, seg.origin)))
    if seg.footprint is not None and not sec.is_empty:
        sec = sec.intersection(seg.footprint)
    return sec


class SegmentSlicer:
    """Exact slicing for a segment field (no subdivision needed).

    Layer ``phi`` = the base's flat section at ``base_z(phi)`` below every
    first-level cut, plus each started segment's tilted section on its layer
    plane: above its own plane and its ancestors', inside its footprint, below
    its children."""

    #: gap between pieces of different owners that touch in one layer (mm): each gets its own
    #: walls, or Orca draws one loop around both and the nozzle jumps between their heights
    GAP = 0.05

    def __init__(self, fld: SegmentField, mesh: Mesh):
        self.field = fld
        self.base = MeshSlicer(mesh)
        self.sectioners = [PlaneSectioner(mesh, s.layer_normal) for s in fld.segments]
        self.overlaps: list[float] = []
        self.last_parts: list = []

    def _surface(self, owner: int, phi: float) -> tuple[float, float, float]:
        if owner < 0:
            return float(self.field.base_z(phi)), 0.0, 0.0
        return self.field.segments[owner].layer_plane(phi)

    def _above(self, plane: Segment, owner: int, phi: float, bounds):
        """XY region where owner's layer ``phi`` lies above ``plane`` (None: nowhere)."""
        a, b, c = self._surface(owner, phi)
        nx, ny, nz = plane.normal
        ox, oy, oz = plane.origin
        x0, y0, x1, y1 = bounds
        pad = 10.0
        region = _halfplane(-nx * ox - ny * oy + nz * (a - oz), nx + nz * b, ny + nz * c,
                            Polygon([(x0 - pad, y0 - pad), (x1 + pad, y0 - pad), (x1 + pad, y1 + pad),
                                     (x0 - pad, y1 + pad)]))
        if plane.footprint is not None and region is not None:
            region = region.intersection(plane.footprint)
        return region

    def _below_children(self, geom, phi: float, owner: int):
        for seg in self.field.segments:
            if seg.parent == owner and not geom.is_empty:
                cut = self._above(seg, owner, phi, geom.bounds)
                if cut is not None:
                    geom = geom.difference(cut)
        return geom

    def slice(self, phi: float):
        fld = self.field
        parts = []
        base = self._below_children(self.base.slice(float(fld.base_z(phi))), phi, -1)
        if not base.is_empty:
            parts.append((-1, base))
        for k, seg in enumerate(fld.segments):
            if phi < seg.phi0 - 1e-9:
                continue
            sec = self.sectioners[k].section(seg.plane_offset(phi))
            if sec.is_empty:
                continue
            if seg.footprint is not None:
                sec = sec.intersection(seg.footprint)
            for p in fld._chain(k):  # above its own plane (with a build direction) and every ancestor's
                if p == k and seg.build is None:
                    continue
                region = self._above(fld.segments[p], k, phi, sec.bounds) if not sec.is_empty else None
                if region is None:  # the layer is below that plane everywhere
                    sec = as_multipolygon(None)
                    break
                sec = sec.intersection(region)
            sec = self._below_children(sec, phi, k)
            if not sec.is_empty:
                parts.append((k, sec))
        self.last_parts = []
        if not parts:
            return as_multipolygon(None)
        merged = shapely.union_all([p for _o, p in parts])
        if sum(p.area for _o, p in parts) - merged.area > 1e-2:
            self.overlaps.append(float(phi))
        out, taken = [], None
        for owner, p in parts:
            if taken is not None:
                p = p.difference(taken.buffer(self.GAP, join_style="mitre"))
            if not p.is_empty:
                out.append(p)
                taken = p if taken is None else taken.union(p)
            self.last_parts.append((owner, p))
        return as_multipolygon(shapely.union_all(out) if out else None)


def _halfplane(A, B, C, box: Polygon):
    """``{(x, y) in box : A + B x + C y > 0}`` as a polygon (None if empty)."""
    coords = np.asarray(box.exterior.coords)[:-1]
    vals = A + B * coords[:, 0] + C * coords[:, 1]
    out, n = [], len(coords)
    for i in range(n):
        p, q, vp, vq = coords[i], coords[(i + 1) % n], vals[i], vals[(i + 1) % n]
        if vp > 0:
            out.append(p)
        if (vp > 0) != (vq > 0):
            out.append(p + vp / (vp - vq) * (q - p))
    return Polygon(out) if len(out) >= 3 else None

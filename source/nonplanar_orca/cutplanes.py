"""Cut planes placed with the Cut planes tool (Unlayered-style multiplanar).

A plane is stored per object, relative to the object (XY from the centre of
its bounding box, Z from its bottom), so it survives moving the object on the
plate::

    {"x": 0, "y": 0, "z": 8,      # a point on the plane (its centre)
     "ax": 0, "ay": 25,           # slope front to back (+ faces the front), left to right (+ faces the right)
     "tilt": 25, "dir": 0,        # the same as tilt and direction (older versions stored only these)
     "split": true,               # each separate piece above it is its own part
     "parts": [{"at": [x, y, z], "build": "plane" | "vertical" | "lean" | {"tilt": t, "dir": d}}]}

Everything above a plane is printed after the material below its cut face,
in layers perpendicular to its build direction. ``build``:

* ``"plane"``     layers parallel to the cut plane (default)
* ``"vertical"``  flat layers (the part is only printed later)
* ``"lean"``      layers perpendicular to the way the part leans
* ``{"tilt", "dir"}`` any direction

Parts are matched to their saved settings by the point ``at`` (the part's
centre when it was set), so editing the model a little keeps them.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import shapely

from .planes import Segment
from .geometry.mesh import Mesh


def normal_from(tilt: float, direction: float) -> tuple[float, float, float]:
    """Unit vector tilted ``tilt`` degrees from vertical towards ``direction``
    (degrees, 0 = +X, 90 = +Y)."""
    t, d = math.radians(float(tilt)), math.radians(float(direction))
    return (math.sin(t) * math.cos(d), math.sin(t) * math.sin(d), math.cos(t))


def normal_from_angles(ax: float, ay: float) -> tuple[float, float, float]:
    """The plane with slope ``ax`` front to back (+: its face turns towards the viewer at
    -Y, the back edge rises) and ``ay`` left to right (+: its face turns to the right, the
    left edge rises): ``z = tan(ax) y - tan(ay) x``, normal ~ ``(tan ay, -tan ax, 1)``.
    The two are independent: changing one turns the plane about its own line along the other."""
    v = np.array([math.tan(math.radians(float(ay))), -math.tan(math.radians(float(ax))), 1.0])
    v /= np.linalg.norm(v)
    return float(v[0]), float(v[1]), float(v[2])


def angles_of(n) -> tuple[float, float]:
    """(ax, ay) of a plane's normal (it must point up)."""
    n = np.asarray(n, dtype=float)
    nz = max(float(n[2]), 1e-9)
    return math.degrees(math.atan(-float(n[1]) / nz)), math.degrees(math.atan(float(n[0]) / nz))


def plane_normal(p: dict) -> tuple[float, float, float]:
    """A stored plane's normal: from its two angles, or (older planes) its tilt and direction."""
    if p.get("ax") is not None or p.get("ay") is not None:
        return normal_from_angles(float(p.get("ax") or 0.0), float(p.get("ay") or 0.0))
    return normal_from(float(p.get("tilt", 0.0)), float(p.get("dir", 0.0)))


def tilt_dir_of(v) -> tuple[float, float]:
    v = np.asarray(v, dtype=float)
    v = v / max(np.linalg.norm(v), 1e-12)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(v[2])))))
    direction = math.degrees(math.atan2(float(v[1]), float(v[0]))) % 360.0 if tilt > 1e-6 else 0.0
    return tilt, direction


@dataclass
class Part:
    """A connected piece of the object above a cut plane."""

    vertices: np.ndarray  # indices into the mesh
    footprint: object  # shapely polygon (XY)
    centroid: tuple[float, float, float]
    base: tuple[float, float, float]  # centre of where it meets the plane
    lean: tuple[float, float]  # (tilt, direction) from base to centroid
    height: float = 0.0


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected-component labels of a graph (edges a-b) by min-label hooking
    and pointer jumping (numpy only)."""
    lab = np.arange(n)
    if not len(a):
        return lab
    for _ in range(200):
        m = lab.copy()
        np.minimum.at(m, a, lab[b])
        np.minimum.at(m, b, lab[a])
        for _ in range(8):
            m2 = m[m]
            if np.array_equal(m2, m):
                break
            m = m2
        if np.array_equal(m, lab):
            break
        lab = m
    return lab


def find_parts(mesh: Mesh, origin, normal, footprint=None, eps: float = 1e-6, min_vertices: int = 3) -> list[Part]:
    """Separate pieces of ``mesh`` above the plane (inside ``footprint``)."""
    v, f = mesh.vertices, mesh.faces
    if not len(v):
        return []
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    o = np.asarray(origin, dtype=float)
    s = (v - o) @ n
    above = s > eps
    if footprint is not None:
        above &= shapely.contains_xy(footprint, v[:, 0], v[:, 1])
    if not above.any():
        return []
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    up = above[edges[:, 0]] & above[edges[:, 1]]
    lab = _components(len(v), edges[up, 0], edges[up, 1])
    # where each piece meets the plane: the crossing edges
    cross = above[edges[:, 0]] != above[edges[:, 1]]
    ce = edges[cross]
    top = np.where(above[ce[:, 0]], ce[:, 0], ce[:, 1])
    bot = np.where(above[ce[:, 0]], ce[:, 1], ce[:, 0])
    t = s[top] / np.maximum(s[top] - s[bot], 1e-12)
    xpts = v[top] + t[:, None] * (v[bot] - v[top])
    parts = []
    for root in np.unique(lab[above]):
        idx = np.nonzero(above & (lab == root))[0]
        if len(idx) < min_vertices:
            continue
        pts = v[idx]
        mine = lab[top] == root
        base_pts = xpts[mine] if mine.any() else pts[np.argsort(s[idx])[:3]]
        hull = shapely.MultiPoint(np.vstack([pts[:, :2], base_pts[:, :2]])).convex_hull.buffer(0.5)
        c = pts.mean(axis=0)
        b = base_pts.mean(axis=0)
        lean = tilt_dir_of(c - b) if np.linalg.norm(c - b) > 1e-6 else (0.0, 0.0)
        parts.append(Part(idx, hull, tuple(c.tolist()), tuple(b.tolist()), lean, float(s[idx].max())))
    return _merge_overlapping(parts, v, n, o)


def _merge_overlapping(parts: list[Part], v, n, o) -> list[Part]:
    """Parts whose outlines overlap at all, seen from above, can't have
    separate layers (membership is by outline): merge them. Even a sliver
    counts: an L-part made of two touching boxes (two shells in one STL) gave
    two parts overlapping along their 1 mm seam, each starting its layers at
    another height, and both printed that strip (10 mm deep plough)."""
    merged = True
    while merged and len(parts) > 1:
        merged = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = parts[i].footprint, parts[j].footprint
                if a.intersection(b).area > 1e-3:
                    idx = np.concatenate([parts[i].vertices, parts[j].vertices])
                    pts = v[idx]
                    c = pts.mean(axis=0)
                    base = 0.5 * (np.asarray(parts[i].base) + np.asarray(parts[j].base))
                    lean = tilt_dir_of(c - base) if np.linalg.norm(c - base) > 1e-6 else (0.0, 0.0)
                    parts[i] = Part(idx, a.union(b).convex_hull, tuple(c.tolist()), tuple(base.tolist()), lean,
                                    max(parts[i].height, parts[j].height))
                    del parts[j]
                    merged = True
                    break
            if merged:
                break
    return parts


def _build_vector(build, plane_n, part: Part | None, max_tilt: float):
    if build in (None, "", "plane"):
        return None
    if build == "vertical":
        return (0.0, 0.0, 1.0)
    if build == "lean":
        if part is None:
            return None
        tilt, d = part.lean
        return normal_from(min(tilt, max_tilt), d)
    if isinstance(build, dict):
        return normal_from(float(build.get("tilt", 0.0)), float(build.get("dir", 0.0)))
    return None


@dataclass
class PlanePlan:
    """What one stored plane turns into: segments and the parts they print."""

    index: int
    normal: tuple[float, float, float]
    origin: tuple[float, float, float]
    parts: list[Part] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    builds: list = field(default_factory=list)  # stored build per part (for the tool)
    disabled: bool = False  # switched off in the Cut planes tool: kept, but not used


def plan_planes(mesh: Mesh, planes: list[dict], offset=(0.0, 0.0, 0.0), max_tilt: float = 80.0,
                name: str = "cut") -> tuple[list[PlanePlan], list[str]]:
    """Segments for stored planes. ``offset`` turns plane coordinates
    (relative to the object) into ``mesh`` coordinates."""
    plans, warnings = [], []
    ox, oy, oz = (float(t) for t in offset)
    for i, p in enumerate(planes or []):
        try:
            nrm = plane_normal(p)
            org = (float(p.get("x", 0.0)) + ox, float(p.get("y", 0.0)) + oy, float(p.get("z", 0.0)) + oz)
        except (TypeError, ValueError):
            warnings.append(f"cut plane {i + 1}: unreadable settings, skipped")
            continue
        plan = PlanePlan(i, nrm, org)
        if p.get("enabled", True) is False:
            plan.disabled = True
            plans.append(plan)
            continue
        if len(mesh.vertices):
            side = (mesh.vertices - np.asarray(org)) @ np.asarray(nrm)
            if side.max() <= 1e-6 or side.min() >= -1e-6:
                plans.append(plan)  # the plane doesn't cut the object: no segments (the caller says so)
                continue
        parts = find_parts(mesh, org, nrm) if p.get("split", True) else []
        stored = list(p.get("parts") or [])
        plane_build = p.get("build")  # one build for an unsplit plane
        if len(parts) <= 1:
            part = parts[0] if parts else None
            entry = _match(stored, part, offset) if part is not None else None
            build = plane_build if plane_build is not None else (entry["build"] if entry else None)
            plan.parts = [part] if part is not None else []
            plan.builds = [build]
            try:
                plan.segments = [Segment(origin=org, normal=nrm, name=f"{name} {i + 1}", build=_build_vector(build, nrm, part, max_tilt))]
            except ValueError as exc:
                warnings.append(f"cut plane {i + 1}: {exc}")
                plan.segments = [Segment(origin=org, normal=nrm, name=f"{name} {i + 1}")]
        else:
            plan.parts = parts
            for k, part in enumerate(parts):
                entry = _match(stored, part, offset)
                build = entry["build"] if entry else None
                plan.builds.append(build)
                # a point on the plane under the part keeps nesting unambiguous
                b = np.asarray(part.base)
                po = tuple((b - np.dot(b - np.asarray(org), nrm) * np.asarray(nrm)).tolist())
                label = f"{name} {i + 1}{chr(ord('a') + k) if k < 26 else k}"
                try:
                    seg = Segment(origin=po, normal=nrm, footprint=part.footprint, name=label,
                                  build=_build_vector(build, nrm, part, max_tilt))
                except ValueError as exc:
                    warnings.append(f"{label}: {exc}")
                    seg = Segment(origin=po, normal=nrm, footprint=part.footprint, name=label)
                plan.segments.append(seg)
        plans.append(plan)
    return plans, warnings


def _match(stored: list[dict], part: Part, offset=(0.0, 0.0, 0.0)) -> dict | None:
    """The stored part entry nearest to this part (within its outline or 5 mm).
    Stored points are relative to the object; ``offset`` moves them into the
    mesh frame, as in plan_planes."""
    best, best_d = None, math.inf
    c = np.asarray(part.centroid)
    for e in stored:
        at = e.get("at")
        try:
            at = [float(at[k]) + float(offset[k]) for k in range(3)]
        except (TypeError, ValueError, IndexError):
            continue
        d = float(np.linalg.norm(np.asarray(at) - c))
        inside = bool(part.footprint.contains(shapely.Point(at[0], at[1])))
        if (inside or d < 5.0) and d < best_d:
            best, best_d = e, d
    return best


# ------------------------------------------------------------------ display
def decimate(mesh: Mesh, max_faces: int = 24000) -> Mesh:
    """Fewer triangles for the tool's 3D view (vertex clustering)."""
    if len(mesh.faces) <= max_faces:
        return mesh
    v, f = mesh.vertices, mesh.faces
    lo, hi = v.min(axis=0), v.max(axis=0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    cell = diag / 400.0
    for _ in range(12):
        q = np.floor((v - lo) / cell).astype(np.int64)
        keys, inv = np.unique(q, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        nf = inv[f]
        ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        nf = nf[ok]
        if len(nf) <= max_faces:
            sums = np.zeros((len(keys), 3))
            np.add.at(sums, inv, v)
            cnt = np.bincount(inv, minlength=len(keys))[:, None]
            nv = sums / np.maximum(cnt, 1)
            nf = np.unique(np.sort(nf, axis=1), axis=0, return_index=True)[1]
            faces = inv[f][ok][np.sort(nf)]
            return Mesh(nv, faces)
        cell *= 1.35
    return mesh


# ------------------------------------------------------------------ storage
#: the Cut planes tool (a Script capability); its config holds the planes
_TOOL = None


def register_tool(cap) -> None:
    global _TOOL
    _TOOL = cap


def saved_objects(primary: dict | None = None) -> dict:
    """``{object name: {"size": [x, y, z], "planes": [...], "frame": ...}}``.

    ``primary`` is the ``cut_planes`` entry of the effective main settings
    (the process preset's, when it has its own): where the Cut planes tool
    stores planes, and what wins. The tool's own store is a fallback for
    planes saved before that, or when the preset could not be written."""
    out = {}
    if _TOOL is not None:
        try:
            data = json.loads(_TOOL.get_config() or "{}")
            objs = data.get("objects") if isinstance(data, dict) else None
            if isinstance(objs, dict):
                out.update(objs)
        except Exception:  # an unreadable tool config must not stop slicing
            pass
    if isinstance(primary, dict):
        out.update(primary)
    return out


def frame_of(linear, origin) -> dict:
    """What the planes are relative to: the object's rotation/scale on the
    plate (3x3) and where its own origin is, in plane coordinates."""
    return {"linear": np.round(np.asarray(linear, dtype=float)[:3, :3], 6).tolist(),
            "origin": np.round(np.asarray(origin, dtype=float).reshape(3), 4).tolist()}


def _z_turn(m: np.ndarray, tol: float = 1e-3, scale_tol: float = 0.03) -> float | None:
    """The angle (degrees) when ``m`` only turns about Z, else None. Scaling
    by a few percent is allowed (filament shrinkage compensation)."""
    if np.abs(m[2, :2]).max() > tol or np.abs(m[:2, 2]).max() > tol or abs(m[2, 2] - 1.0) > scale_tol:
        return None
    r = m[:2, :2]
    sx, sy = float(np.linalg.norm(r[:, 0])), float(np.linalg.norm(r[:, 1]))
    if abs(sx - 1.0) > scale_tol or abs(sy - 1.0) > scale_tol or np.linalg.det(r) < 0:
        return None
    if abs(float(np.dot(r[:, 0] / sx, r[:, 1] / sy))) > tol:
        return None
    return math.degrees(math.atan2(r[1, 0], r[0, 0]))


def _turn_build(b, turn: float):
    if isinstance(b, dict):
        return dict(b, dir=round((float(b.get("dir", 0.0)) + turn) % 360.0, 4))
    return b


def reframe(entry: dict | None, linear=None, origin=None, vertices=None) -> tuple[list[dict], str | None]:
    """The saved planes of one object, moved to where the object is now.

    ``linear`` is the object's current 3x3 rotation/scale, ``origin`` where
    its own origin is now and ``vertices`` its mesh, both in plane coordinates
    (XY centred on the bounding box, bottom at 0). Turning the object about Z
    (by hand or by Arrange) turns its planes with it. Returns ``(planes,
    problem)``; problem is "size" when the object changed size or shape and
    "turned" when it was tilted, mirrored or scaled since, and then no planes.
    """
    entry = entry or {}
    planes = list(entry.get("planes") or [])
    size, fr = entry.get("size"), entry.get("frame")
    v = None if vertices is None else np.asarray(vertices, dtype=float)
    if not fr or linear is None or origin is None:  # saved before frames were stored
        if v is not None and len(v) and not size_matches(size, v.max(axis=0) - v.min(axis=0)):
            return [], "size"
        return planes, None
    try:
        l0 = np.asarray(fr["linear"], dtype=float).reshape(3, 3)
        o0 = np.asarray(fr["origin"], dtype=float).reshape(3)
        m = np.asarray(linear, dtype=float)[:3, :3] @ np.linalg.inv(l0)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return [], "turned"
    turn = _z_turn(m)
    if turn is None:
        return [], "turned"
    o1 = np.asarray(origin, dtype=float).reshape(3)
    if v is not None and len(v):
        back = (v - o1) @ np.linalg.inv(m).T + o0
        if not size_matches(size, back.max(axis=0) - back.min(axis=0)):
            return [], "size"

    def move(pt):
        return [round(float(t), 4) for t in m @ (np.asarray(pt, dtype=float) - o0) + o1]

    out = []
    for p in planes:
        q = dict(p)
        q["x"], q["y"], q["z"] = move([p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0)])
        q["dir"] = round((float(p.get("dir", 0.0)) + turn) % 360.0, 4)
        if p.get("ax") is not None or p.get("ay") is not None:  # the normal turns about Z with the object
            c, sn = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            n = plane_normal(p)
            q["ax"], q["ay"] = (round(v, 4) for v in angles_of((c * n[0] - sn * n[1], sn * n[0] + c * n[1], n[2])))
        if "build" in p:
            q["build"] = _turn_build(p["build"], turn)
        q["parts"] = [dict(e, at=move(e["at"]), build=_turn_build(e.get("build"), turn))
                      for e in p.get("parts") or [] if isinstance(e, dict) and len(e.get("at") or ()) == 3]
        out.append(q)
    return out, None


def size_matches(saved_size, size, rel: float = 0.02, abs_tol: float = 0.5) -> bool:
    """Planes are kept only for the object size they were placed on."""
    if saved_size is None:
        return True
    try:
        a = np.asarray(saved_size, dtype=float)
        b = np.asarray(size, dtype=float)
    except (TypeError, ValueError):
        return False
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= np.maximum(abs_tol, rel * np.abs(b))))

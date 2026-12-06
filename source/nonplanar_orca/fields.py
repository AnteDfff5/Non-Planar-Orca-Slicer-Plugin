"""Layer fields: non-planar layers as level sets of a scalar field phi(x, y, z).

1. Orca slices the object as usual, but the plugin replaces every layer's
   outline with the XY section of the level set ``phi = layer value``
   ("layer space"). XY stays real; only the height is reinterpreted.
2. Orca plans walls, infill, overhangs... in layer space.
3. Every toolpath point ``(x, y, phi)`` is mapped back to its real height by
   solving ``phi(x, y, z) = phi``, and its plastic is scaled to the real
   layer thickness.

Every field here has ``dphi/dz > 0`` (each vertical line crosses each layer
once) and ``phi <= z`` (the layers fit in the object's own layer stack: stock
Orca makes layers only up to the part's real height).

This module has the smooth fields (slant, conical, conformal, waves); cut
planes are in :mod:`.planes`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .geometry.mesh import Mesh, MeshSlicer
from .geometry.raster import Grid, gaussian_smooth, rasterize, sample
from .waves import WavePattern



def _footprint_points(mesh: Mesh, n: int):
    """XY of the vertices, then of an n x n grid over the footprint's box."""
    v = mesh.vertices
    lo, hi = v[:, :2].min(axis=0), v[:, :2].max(axis=0)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], n))
    return np.concatenate([v[:, 0], gx.ravel()]), np.concatenate([v[:, 1], gy.ravel()])

class Field:
    """Base class: subclasses implement :meth:`phi` and :meth:`grad`."""

    #: True when slicing needs the mesh subdivided first (the map isn't affine)
    nonlinear: bool = True

    def phi(self, x, y, z) -> np.ndarray:
        raise NotImplementedError

    def grad(self, x, y, z) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def z_of(self, x, y, phi, **_) -> np.ndarray:
        raise NotImplementedError

    def thickness_factor(self, x, y, z) -> np.ndarray:
        """Plastic multiplier for a layer-space bead: the real vertical layer
        thickness per unit of phi, ``1 / (dphi/dz)``. The material between
        layers ``phi`` and ``phi + d`` over an XY area ``A`` is ``A d / phi_z``
        whatever the tilt, so a bead keeps its XY width and length and only
        scales by ``1 / phi_z``."""
        return 1.0 / np.maximum(self.grad(x, y, z)[2], 1e-6)

    def tilt_deg(self) -> float:
        """The steepest tilt of the layers (an upper bound is fine)."""
        return 0.0

    def slicer(self, mesh: Mesh, max_edge: float = 1.0):
        return FieldSlicer(self, mesh, max_edge)


class PlanarField(Field):
    nonlinear = False

    def phi(self, x, y, z):
        return np.asarray(z, dtype=float)

    def grad(self, x, y, z):
        z = np.asarray(z, dtype=float)
        return np.zeros_like(z), np.zeros_like(z), np.ones_like(z)

    def z_of(self, x, y, phi, **_):
        return np.asarray(phi, dtype=float)


class RampedField(Field):
    """``phi = z - s(z) g(x, y)``, ``g >= 0`` where it thickens, ``s`` ramping 0 -> 1.

    Flat layers below ``start``, fully shaped above ``start + ramp``. While
    morphing, a point with lift ``g`` gains ``g / ramp`` per mm, so its layers
    are ``1 / (1 - g / ramp)`` times thicker there: :meth:`ensure_monotonic`
    lengthens the ramp to keep that under a limit."""

    start: float = 1.0
    ramp: float = 5.0

    def g(self, x, y):
        raise NotImplementedError

    def g_grad(self, x, y):
        raise NotImplementedError

    def s(self, z):
        z = np.asarray(z, dtype=float)
        if self.ramp <= 0:
            return (z >= self.start).astype(float)
        return np.clip((z - self.start) / self.ramp, 0.0, 1.0)

    def s_d(self, z):
        z = np.asarray(z, dtype=float)
        if self.ramp <= 0:
            return np.zeros(z.shape)
        return np.where((z > self.start) & (z < self.start + self.ramp), 1.0 / self.ramp, 0.0)

    def phi(self, x, y, z):
        return np.asarray(z, dtype=float) - self.s(z) * self.g(x, y)

    def z_of(self, x, y, phi, **_):
        """Closed-form inverse (piecewise linear in z for a linear ramp)."""
        x, y, phi = np.broadcast_arrays(*(np.asarray(t, dtype=float) for t in (x, y, phi)))
        g = np.asarray(self.g(x, y), dtype=float)
        a, r = self.start, self.ramp
        if r <= 0:
            return np.where(phi <= a, phi, phi + g)
        k = g / r  # < 1 (ensure_monotonic)
        mid = (phi - a * k) / np.maximum(1.0 - k, 1e-9)
        return np.where(phi <= a, phi, np.where(phi >= a + r - g, phi + g, mid))

    def grad(self, x, y, z):
        gx, gy = self.g_grad(x, y)
        s = self.s(z)
        return -s * gx, -s * gy, 1.0 - self.s_d(z) * self.g(x, y)

    def _g_samples(self, mesh: Mesh, n: int = 161) -> np.ndarray:
        """g at the vertices and on a grid over the XY footprint (its extremes
        are often between vertices: a cone's apex over a box)."""
        return np.asarray(self.g(*_footprint_points(mesh, n)), dtype=float)

    def ensure_monotonic(self, mesh: Mesh, max_thickness_ratio: float = 1.6, min_thickness_ratio: float = 0.5) -> None:
        """Lengthen the ramp so morphing layers stay within
        [min, max] x the layer height (g > 0 thickens, g < 0 thins)."""
        if not len(mesh.vertices):
            return
        g = self._g_samples(mesh)
        gpos, gneg = float(max(g.max(), 0.0)), float(max(-g.min(), 0.0))
        need = 0.0
        if gpos > 0:
            need = gpos / (1.0 - 1.0 / max(max_thickness_ratio, 1.05))
        if gneg > 0:
            need = max(need, gneg / (1.0 / min(max(min_thickness_ratio, 0.05), 0.95) - 1.0))
        need *= 1.01  # a sampled extreme can sit a little under the true one
        if self.ramp < need:
            self.ramp = need


@dataclass
class SlantField(RampedField):
    """Planar layers tilted by ``angle``, sloping *down* towards ``direction``.

    ``direction`` (degrees, 0 = +X) is the way an overhang leans; tilting the
    layers down that way reduces the overhang by ``angle``. The layer at phi
    is ``z = phi + s * (d_max - d) tan(angle)``, ``d`` the coordinate along
    ``direction``. Past the part's far side (``d < d_min``) the layers stay
    level: a tilted surface extended sideways would keep rising (travels from
    a neighbour 140 mm away climbed to 175 mm over a 20 mm part)."""

    start: float = 2.0
    ramp: float = 0.0
    angle: float = 15.0
    direction: float = 0.0
    d_max: float = 0.0  # set by fit()
    d_min: float = -math.inf

    def _u(self):
        a = math.radians(self.direction)
        return math.cos(a), math.sin(a)

    def _d(self, x, y):
        ux, uy = self._u()
        return np.asarray(x, dtype=float) * ux + np.asarray(y, dtype=float) * uy

    def g(self, x, y):
        span = self.d_max - self.d_min
        return np.clip(self.d_max - self._d(x, y), 0.0, span) * math.tan(math.radians(self.angle))

    def g_grad(self, x, y):
        ux, uy = self._u()
        t = math.tan(math.radians(self.angle))
        d = self._d(x, y)
        live = (d < self.d_max) & (d > self.d_min)
        return np.where(live, -ux * t, 0.0), np.where(live, -uy * t, 0.0)

    def fit(self, mesh: Mesh, max_thickness_ratio: float = 1.6) -> "SlantField":
        v = mesh.vertices
        if len(v):
            d = self._d(v[:, 0], v[:, 1])
            self.d_max, self.d_min = float(d.max()), float(d.min())
        self.ensure_monotonic(mesh, max_thickness_ratio)
        return self

    def tilt_deg(self) -> float:
        return float(self.angle)


@dataclass
class ConicalField(RampedField):
    """Cone-shaped layers around a vertical axis at ``center``.

    ``outward``: layers fall away from the axis (a tent), for overhangs that
    grow outwards (mushrooms, flared rims). Inward: layers rise away from the
    axis (a bowl), for overhangs that grow inwards (domes closing over a
    cavity). Beyond the part's radius ``r_max`` both stay level."""

    start: float = 1.0
    ramp: float = 0.0
    angle: float = 20.0
    center: tuple[float, float] = (0.0, 0.0)
    outward: bool = True
    r_max: float = math.inf  # set by fit()

    def _r(self, x, y):
        return np.hypot(np.asarray(x, dtype=float) - self.center[0], np.asarray(y, dtype=float) - self.center[1])

    def g(self, x, y):
        r = np.minimum(self._r(x, y), self.r_max)
        depth = (self.r_max - r) if self.outward else r
        return np.maximum(depth, 0.0) * math.tan(math.radians(self.angle))

    def g_grad(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        r = np.maximum(self._r(x, y), 1e-9)
        t = math.tan(math.radians(self.angle)) * (-1.0 if self.outward else 1.0)
        live = r < self.r_max
        return np.where(live, t * (x - self.center[0]) / r, 0.0), np.where(live, t * (y - self.center[1]) / r, 0.0)

    def fit(self, mesh: Mesh, max_thickness_ratio: float = 1.6) -> "ConicalField":
        v = mesh.vertices
        if len(v):
            self.r_max = float(np.max(self._r(v[:, 0], v[:, 1])))
        self.ensure_monotonic(mesh, max_thickness_ratio)
        return self

    def tilt_deg(self) -> float:
        return float(self.angle)


@dataclass
class WaveField(RampedField):
    """Whole-object waves: ``phi = z - s(z) A (1 + w(x, y))``, flat below ``start``."""

    start: float = 1.0
    ramp: float = 0.0
    wave: WavePattern | None = None

    def g(self, x, y):
        return self.wave.amplitude * (1.0 + self.wave.unit(x, y))

    def g_grad(self, x, y):
        gx, gy = self.wave.unit_grad(x, y)
        return self.wave.amplitude * gx, self.wave.amplitude * gy

    def tilt_deg(self) -> float:
        return float(math.degrees(math.atan(self.wave.amplitude * self.wave.k)))

    def fit(self, mesh: Mesh, max_thickness_ratio: float = 1.6) -> "WaveField":
        self.ensure_monotonic(mesh, max_thickness_ratio)
        return self


@dataclass
class ConformalField(RampedField):
    """Layers that morph from flat into copies of the part's top surface.

    ``g(x, y)`` is the top's height above its lowest point, slope-limited (so
    the head can follow) and smoothed. Above ``start + ramp`` every layer is
    the top shifted down: the top is flat in layer space, Orca plans normal
    top layers, and they print following the curve. Where the top is steeper
    than ``max_angle`` the layers stay under it (see :func:`conformal_notes`)."""

    start: float = 0.0
    ramp: float = 0.0
    grid: Grid | None = None
    G: np.ndarray | None = None  # slope-limited lift map (mm)
    max_angle: float = 25.0
    foot: np.ndarray | None = None  # grid cells under the part
    top_H: np.ndarray | None = field(default=None, repr=False, compare=False)  # the part's top
    shape: np.ndarray | None = field(default=None, repr=False, compare=False)  # the lift map before the offset

    def _g_samples(self, mesh: Mesh, n: int = 161) -> np.ndarray:
        """g where the part is (a round part's bounding-box corners mean nothing)."""
        if self.foot is None:
            return super()._g_samples(mesh, n)
        xs, ys = _footprint_points(mesh, n)
        keep = np.isfinite(sample(np.where(self.foot, 1.0, np.nan), self.grid, xs, ys))
        keep[: len(mesh.vertices)] = True
        return np.asarray(self.g(xs[keep], ys[keep]), dtype=float)

    def g(self, x, y):
        v = sample(self.G, self.grid, x, y, fill=0.0)
        return np.where(np.isfinite(v), v, 0.0)

    def g_grad(self, x, y):
        h = 0.5 * self.grid.res
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        return (self.g(x + h, y) - self.g(x - h, y)) / (2 * h), (self.g(x, y + h) - self.g(x, y - h)) / (2 * h)

    def tilt_deg(self) -> float:
        return float(self.max_angle)

    @staticmethod
    def build(mesh: Mesh, start: float | None = None, max_angle: float = 25.0, resolution: float = 0.25,
              max_thickness_ratio: float = 1.6, min_thickness_ratio: float = 0.5, smooth: float = 0.35,
              top: float | None = None) -> "ConformalField":
        """Fit to a part: the lift map from its top, offset so the morph
        thickens high areas and thins low ones within the given ratios."""
        lo, hi = mesh.bounds
        top = float(hi[2]) if top is None else float(top)
        grid = Grid.around(lo[0], lo[1], hi[0], hi[1], resolution, pad=4 * resolution)
        H, _ = rasterize(mesh, grid, "top")
        foot = np.isfinite(H)
        if not foot.any():
            raise ValueError("conformal layers: the part has no top")
        hmin = float(H[foot].min())
        tan_a = math.tan(math.radians(max_angle))
        # outside the part nothing limits the slope (as height 0 it pulled a high rim flat)
        G = _slope_limit(np.where(foot, H - hmin, np.inf), grid.res, tan_a)
        if smooth > 0:
            G = _slope_limit(np.where(foot, gaussian_smooth(G, smooth / grid.res, mask=foot), np.inf), grid.res, tan_a)
        G = np.maximum(G, 0.0)
        gmax = float(G[foot].max())
        a = 1.0 - 1.0 / max(max_thickness_ratio, 1.05)  # thickening per mm of ramp
        b = 1.0 / min(max(min_thickness_ratio, 0.05), 0.95) - 1.0  # thinning per mm of ramp
        f = ConformalField(grid=grid, G=G - gmax * b / (a + b), max_angle=max_angle, foot=foot)  # shortest ramp
        f.top_H, f.shape = H, G.copy()
        f.ensure_monotonic(mesh, max_thickness_ratio, min_thickness_ratio)
        f.start = float(max(1.0, hmin - f.ramp) if start is None else start)  # conformal by the top's lowest point
        v = mesh.subdivided(2.0).vertices
        excess = float(np.max(f.phi(v[:, 0], v[:, 1], v[:, 2]))) - top
        if excess > 1e-6:  # must fit in Orca's layer stack: pull everything down (thickens, never thins)
            f.G = f.G + excess
            f.ramp = 0.0
            f.ensure_monotonic(mesh, max_thickness_ratio, min_thickness_ratio)
        return f


def _slope_limit(G: np.ndarray, res: float, tan_a: float, iterations: int = 400) -> np.ndarray:
    """The largest function <= G with slope at most ``tan_a`` (8-neighbour min-plus passes)."""
    out = G.astype(float).copy()
    d1, d2 = tan_a * res, tan_a * res * math.sqrt(2.0)
    for _ in range(iterations):
        prev = out
        p = np.pad(out, 1, mode="edge")
        out = np.minimum(out, np.minimum.reduce([
            p[1:-1, :-2] + d1, p[1:-1, 2:] + d1, p[:-2, 1:-1] + d1, p[2:, 1:-1] + d1,
            p[:-2, :-2] + d2, p[:-2, 2:] + d2, p[2:, :-2] + d2, p[2:, 2:] + d2]))
        if np.allclose(out, prev):
            break
    return out


class FieldSlicer:
    """Slices the layer-space image of a mesh, ``T(p) = (x, y, phi(p))``."""

    def __init__(self, fld: Field, mesh: Mesh, max_edge: float = 1.0):
        m = mesh.subdivided(max_edge) if fld.nonlinear else mesh
        self.mesh_phi = m.mapped(lambda v: np.stack([v[:, 0], v[:, 1], fld.phi(v[:, 0], v[:, 1], v[:, 2])], 1))
        self._slicer = MeshSlicer(self.mesh_phi)
        self.overlaps: list[float] = []

    def slice(self, phi: float):
        return self._slicer.slice(phi)

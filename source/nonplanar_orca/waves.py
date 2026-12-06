"""Wave patterns (PancakeSlicer's "non-planar waves" idea, independent code).

``w(x, y)`` in [-1, 1]: ``waves`` (parallel crests along ``direction``,
degrees, 0 = +X), ``ripple`` (rings from ``center``) or ``crosshatch``. Used
three ways: ``top`` (top shells ripple by up to half a layer), ``infill``
(sparse infill rises by up to half a layer, the same in every layer, so they
nest) and ``whole`` (every layer above a flat base ripples:
:class:`.fields.WaveField`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class WavePattern:
    amplitude: float = 0.4  # peak height (mm)
    wavelength: float = 30.0  # crest to crest (mm)
    pattern: str = "waves"  # waves | ripple | crosshatch
    direction: float = 45.0  # degrees, for "waves"
    center: tuple[float, float] = (0.0, 0.0)  # for "ripple"

    @property
    def k(self) -> float:
        return 2 * math.pi / max(self.wavelength, 1e-6)

    def unit(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if self.pattern == "ripple":
            return np.sin(self.k * np.hypot(x - self.center[0], y - self.center[1]))
        if self.pattern == "crosshatch":
            return 0.5 * (np.sin(self.k * x) + np.sin(self.k * y))
        a = math.radians(self.direction)
        return np.sin(self.k * (x * math.cos(a) + y * math.sin(a)))

    def unit_grad(self, x, y):
        x, y, k = np.asarray(x, dtype=float), np.asarray(y, dtype=float), self.k
        if self.pattern == "ripple":
            dx, dy = x - self.center[0], y - self.center[1]
            r = np.maximum(np.hypot(dx, dy), 1e-9)
            c = k * np.cos(k * r)
            return c * dx / r, c * dy / r
        if self.pattern == "crosshatch":
            return 0.5 * k * np.cos(k * x), 0.5 * k * np.cos(k * y)
        a = math.radians(self.direction)
        c = k * np.cos(k * (x * math.cos(a) + y * math.sin(a)))
        return c * math.cos(a), c * math.sin(a)

    def top_dz(self, layer_height: float):
        """Ripple for top shells: +-amplitude, at most half a layer."""
        amp = min(self.amplitude, 0.5 * layer_height)
        return lambda x, y: amp * self.unit(x, y)

    def infill_dz(self, layer_height: float):
        """Lift for sparse infill: 0 .. amplitude, at most half a layer."""
        amp = min(self.amplitude, 0.5 * layer_height)
        return lambda x, y: 0.5 * amp * (1.0 + self.unit(x, y))

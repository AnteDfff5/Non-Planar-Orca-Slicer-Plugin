"""Toolpaths the plugin prints itself (curved shells, curved bottoms, re-sliced support, columns)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ShellPath:
    points: np.ndarray  # (N, 3) mm, object frame (z without the raft and z offset)
    flow: np.ndarray  # (N-1,) flow multiplier per segment (1 = nominal)
    role: str = "fill"  # "perimeter" | "fill"
    closed: bool = False


@dataclass
class Shell:
    """One layer of inserted toolpaths, printed after the object's last label
    block of the layer it is filed under."""

    component: int  # connected region it belongs to (-1: none)
    index: int  # curved tops: 1 = the visible top shell, 0 = ironing; printed highest index first
    insert_after_layer: int  # the planar layer it goes after
    width: float
    thickness: float
    mm3_per_mm: float
    paths: list[ShellPath] = field(default_factory=list)
    role: str = "Top surface"  # Orca's feature name, written as ;TYPE:
    speed: float | None = None  # mm/s; None: the role's default
    kind: str = ""  # what it is, written as a comment
    tool: int | None = None  # the filament Orca printed it with (None: whatever is loaded at the end of the layer)

    @property
    def max_z(self) -> float:
        return max((float(p.points[:, 2].max()) for p in self.paths if len(p.points)), default=0.0)

    @property
    def is_support(self) -> bool:
        return self.role.startswith("Support")

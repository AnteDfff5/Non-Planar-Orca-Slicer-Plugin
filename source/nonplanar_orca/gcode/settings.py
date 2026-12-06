"""What the rewriter needs to know: the machine, and what to do with each object."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class MachineSettings:
    filament_diameter: float = 1.75
    flow_ratio: float = 1.0
    retract_length: float = 0.8
    retract_speed: float = 30.0  # mm/s
    retract_min_travel: float = 1.0  # mm: a longer travel goes retracted (Orca's retraction_minimum_travel)
    #: the print head (the Non-planar settings' clearance): checked where the plugin prints on the prime tower
    head_radius: float = 40.0
    head_nozzle: float = 2.0
    gantry_height: float = 0.0
    #: the plugin's own filament changes purge on top of Orca's prime tower when they can
    tower_prime: bool = True
    deretract_speed: float = 30.0
    travel_speed: float = 200.0
    travel_speed_z: float = 12.0
    travel_lift: float = 0.6  # over the highest material on a lifted travel
    #: a travel Orca didn't retract for (it stays at the layer) follows the layer surface in one move
    #: instead of up, across and down: thousands of such hops per layer are thousands of stops
    skim_travels: bool = True
    skim_tol: float = 0.1
    skim_max_len: float = 5.0  # longer no-retract travels cross infill at a height we can't follow
    skim_max_slope: float = 1.8  # tan of the steepest layer that still skims (about 61 deg)
    skim_max_dz: float = 3.0
    max_segment: float = 0.5  # sampling length of remapped moves
    #: written moves stay within this of the true path (mm); finer, Z changes by microns per move
    #: and flips direction on sampling noise, and the printer brakes at every flip
    z_tolerance: float = 0.02
    #: written Z changes only when the path moved by this much (mm)
    z_hold: float = 0.01
    top_speed: float = 60.0  # mm/s for inserted shells
    iron_speed: float = 20.0
    bbl_tags: bool = False  # write "; FEATURE:" instead of ";TYPE:"
    z_offset: float = 0.0  # G-code Z = print_z + z_offset
    max_print_height: float = 0.0  # refuse output above this (0: Orca's printable height)
    printable_height: float = 0.0
    relative_e: bool = True  # only used when the file never says
    firmware_retract: bool = False  # G10 / G11
    #: mm^3/s (0: unknown). Orca keeps its speeds under it for the layer it sliced; a thicker layer
    #: pushes more plastic per mm at the same speed
    max_volumetric: float = 0.0
    support_columns: bool = True  # print columns under support that would start in the air
    #: per-filament values from Orca's lists (index = tool); ``use_tool`` copies them in
    per_tool: dict = field(default_factory=dict)

    def use_tool(self, tool: int) -> None:
        for key, values in self.per_tool.items():
            if values:
                setattr(self, key, values[min(max(int(tool), 0), len(values) - 1)])

    @property
    def filament_area(self) -> float:
        return math.pi * (self.filament_diameter / 2.0) ** 2

    @property
    def z_feed(self) -> str:
        return f"F{int(round(self.travel_speed_z * 60))}"


@dataclass
class ObjectTransform:
    """What to do with one object (all its copies) in the G-code.

    Coordinates passed to the callables are the object's slicing frame in XY
    and G-code Z (``z_shift`` = raft + printer z offset is already added)."""

    name: str
    z_shift: float = 0.0
    #: (x, y, phi) -> real z; None: the object is planar
    z_of: Callable | None = None
    #: (x, y, phi, phi_own) -> real z: who owns a point is decided at the height its outline was sliced
    z_of_owned: Callable | None = None
    #: (x, y, real z) -> phi: where a cut plane leaves a gap in layer space the round trip fails
    phi_of: Callable | None = None
    #: (x, y, real z) -> plastic multiplier (1 / dphi/dz)
    flow_of: Callable | None = None
    #: tan of the steepest layer tilt
    layer_slope: float = 0.0
    #: the part's top in G-code Z: travels never climb a layer surface above it
    z_top: float | None = None
    #: first printed layer: its extrusion box (slicing frame) and print_z, to place each copy
    first_layer_bbox: tuple[float, float, float, float] | None = None
    first_layer_z: float | None = None
    #: where the slicing frame's origin sits on the plate, per instance (tells same-named objects apart)
    world_xy: list = field(default_factory=list)
    seq: int = 0  # the newer slice wins a tie
    #: filled by calibration: copy -> G-code XY of the slicing frame's origin
    offsets: dict[int, tuple[float, float]] = field(default_factory=dict)
    #: layer z (rounded, object labels' Z) -> toolpaths printed after the object's last block in that layer
    shells_after_z: dict[float, list] = field(default_factory=dict)
    # ---- supports (field modes)
    inside: Callable | None = None  # (x, y, z) -> inside the part
    support_needed: Callable | None = None  # (x, y, z) -> holds up a surface that needs it
    support_touch: Callable | None = None  # (x, y, z) -> a surface that needs support is just above
    #: supports planned on the part cut flat: printed in the flat base layers (support_z_of, support_flow) ...
    support_flat: bool = False
    #: ... and, above the cut planes, re-sliced into the tilted layers
    support_reslice: bool = False
    #: ... or printed flat at the heights Orca planned, each piece just before the plugin's layers reach it
    support_interleave: bool = False
    support_z_of: Callable | None = None
    support_flow: Callable | None = None
    # ---- extras (planar objects)
    clip_by_z: dict[float, object] = field(default_factory=dict)  # curved bottoms: area whose planar moves go
    obstacles_after_z: dict[float, list] = field(default_factory=dict)  # curved bottoms: (footprint, z top)
    wave_mode: str = "off"  # "top" | "infill"
    wave: object | None = None
    bridge_air: dict[float, object] = field(default_factory=dict)
    bridge_params: object | None = None

    @property
    def has_work(self) -> bool:
        return bool(self.z_of is not None or self.shells_after_z or self.obstacles_after_z or self.wave is not None
                    or self.clip_by_z or self.bridge_params is not None)


def settings_from_config(get: Callable[[str], str | None]) -> MachineSettings:
    """Machine settings from an Orca ``config_value`` style getter."""

    def values(key):
        v = get(key)
        if v is None or str(v).strip() == "":
            return []
        out = []
        for p in re.split(r"[,;]", str(v)):
            p = p.strip().rstrip("%")
            if p:
                try:
                    out.append(float(p))
                except ValueError:
                    return []
        return out

    def num(key, default):
        vals = values(key)
        return vals[0] if vals else default

    def flag(key) -> bool | None:
        v = get(key)
        return None if v is None or str(v).strip() == "" else str(v).strip().lower() in ("1", "true")

    s = MachineSettings()
    s.filament_diameter = num("filament_diameter", s.filament_diameter)
    s.flow_ratio = num("filament_flow_ratio", num("extrusion_multiplier", s.flow_ratio))
    s.retract_length = num("retraction_length", s.retract_length)
    s.retract_speed = num("retraction_speed", s.retract_speed)
    s.retract_min_travel = num("retraction_minimum_travel", s.retract_min_travel)
    s.deretract_speed = num("deretraction_speed", 0.0) or s.retract_speed
    s.travel_speed = num("travel_speed", s.travel_speed)
    # Orca's travel_speed_z 0 means as fast as the machine allows (A1: 30 mm/s)
    s.travel_speed_z = num("travel_speed_z", 0.0) or min(s.travel_speed, num("machine_max_speed_z", 12.0))
    s.travel_lift = max([s.travel_lift] + values("z_hop"))
    s.top_speed = num("top_surface_speed", s.top_speed)
    s.iron_speed = num("ironing_speed", s.iron_speed)
    s.z_offset = num("z_offset", 0.0)
    s.printable_height = num("printable_height", 0.0)
    s.firmware_retract = bool(flag("use_firmware_retraction"))
    s.max_volumetric = num("filament_max_volumetric_speed", 0.0)
    flow = values("filament_flow_ratio") or values("extrusion_multiplier")
    deret = [d or r for d, r in zip(values("deretraction_speed"), values("retraction_speed"))]
    for key, vals in (("filament_diameter", values("filament_diameter")), ("flow_ratio", flow),
                      ("retract_length", values("retraction_length")), ("retract_speed", values("retraction_speed")),
                      ("retract_min_travel", values("retraction_minimum_travel")),
                      ("deretract_speed", deret), ("max_volumetric", values("filament_max_volumetric_speed"))):
        if len(vals) > 1:
            s.per_tool[key] = vals
    printer = f"{get('printer_model') or ''} {get('printer_settings_id') or ''}".lower()
    s.bbl_tags = "bambu" in printer or str(get("gcode_flavor") or "").lower() == "bbl"
    rel = flag("use_relative_e_distances")
    if rel is not None:
        s.relative_e = rel
    return s

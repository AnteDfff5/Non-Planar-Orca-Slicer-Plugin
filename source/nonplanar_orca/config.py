"""Settings, and per-object ``np:`` modifiers.

Global settings are the plugin's config (the process preset's override when
it has one). Per object: add a modifier (right click > Add modifier) and name
it starting with ``np:``. A modifier that changes no Orca setting doesn't
affect slicing, and Orca saves its place and size in the 3MF.

==============================  =============================================
modifier name                   effect
==============================  =============================================
``np:off``                      no non-planar processing for this object
``np:planar``                   flat layers, extras only (waves, bridges...)
``np:curved_tops [k=v ...]``    curved tops for this object
``np:tilted [k=v ...]``         tilted layers, e.g. ``np:tilted angle=20 dir=90``
``np:conical [k=v ...]``        conical layers, e.g. ``np:conical angle=15 inward``
``np:conformal [k=v ...]``      layers that morph into the top surface
``np:cut``                      a cut plane: the modifier's thinnest axis is the
                                plane's normal, its shadow bounds the cut
``np:block``                    no curved tops inside this modifier's shadow
``np:enforce``                  curved tops only inside enforce shadows
==============================  =============================================
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field

MODES = ("off", "planar", "curved_tops", "tilted", "conformal", "conical")
HEAD_CHECKS = ("warn", "avoid", "off")

DEFAULTS: dict = {
    "mode": "off",  # the user picks one (settings page); saving cut planes switches Off to tilted
    # the print head, measured as Unlayered Slicer asks for it; by default a stock Bambu Lab A1 (part fan,
    # ducts and silicone sock fitted): the safe start, users enter their own head on the Print head tab
    "clearance": {
        "envelope_radius": 60.0,  # mm: nothing on the head is further than this from the tip (0: no check)
        "angle_xpos": 10.0, "angle_xneg": 10.0,  # deg from the bed: the steepest line from the tip that
        "angle_ypos": 8.0, "angle_yneg": 10.0,  # clears each side (90 = flush with the nozzle)
        "gantry_height": 25.0,  # mm from the tip to the gantry above it (0: not measured)
        "nozzle_height": 4.8,  # mm the nozzle sticks out below the heater; the pyramid starts there
    },
    "head_check": "warn",  # warn: slice as asked and say where the head may touch; avoid: keep those areas flat; off
    "max_tilt": 0.0,  # warn about layers leaning more than this (deg; 0: no warning)
    "max_segment": 0.5,  # mm, subdivision of remapped moves
    "travel_lift": 0.6,  # mm over the highest material on lifted travels
    "max_print_height": 0.0,  # refuse output above this (0: Orca's printable height)
    "curved_tops": {
        "shells": 3, "max_angle": 35.0, "min_angle": 3.0, "min_area": 10.0, "resolution": 0.25,
        "fill_angle": 45.0, "perimeters": 1,
        "line_width": 0.0,  # 0: Orca's top surface line width
        "speed": 0.0,  # mm/s, 0: Orca's top surface speed
        "ironing": False,
        "top_flow": 1.0,  # the visible top shell
        "flow_by_slope": [1.0, 1.0, 1.0, 1.0, 1.0],  # every shell, at 0/10/20/30/40 deg
        "slope_lift": False, "tip_diameter": 0.0,  # raise the top shell on slopes (0: 2.5 x nozzle)
        "top_pattern": "auto",  # lines | concentric | spiral | auto (spiral on round tops)
        "continuous": False,  # join fill lines into longer runs
    },
    # tilted: cut planes (Cut planes tool, np:cut), else automatic cuts for leaning branches
    # (segments.auto), else the whole part tilts by slant.angle towards slant.direction
    "slant": {"angle": 15.0, "direction": 0.0, "start_height": 2.0, "max_thickness_ratio": 1.6},
    "segments": {"max_tilt": 40.0, "max_thickness_ratio": 1.6, "auto": True, "min_lean": 10.0},
    "conical": {"angle": 20.0, "outward": True, "start_height": 1.0, "max_thickness_ratio": 1.6, "center": None},
    # conformal.top_shells: finish the top with that many curved shells (0: off), planned in layer space, so the
    # top is continuous even where the layers can't follow it; top_max_angle 0: curved_tops.max_angle
    "conformal": {"max_angle": 25.0, "start_height": None, "max_thickness_ratio": 1.6, "min_thickness_ratio": 0.5,
                  "top_shells": 0, "top_max_angle": 0.0},
    # supports for tilted layers: planned on the part's real shape; trees with cut planes planned flat and
    # re-sliced above the planes; columns under support that would start in the air; flat (opt-in): all flat
    "supports": {"real_shape": True, "interleave": True, "flat": False, "reslice": True, "columns": False},  # columns: opt-in safety net
    "bridges": {"enabled": False, "sag_ratio": 0.0125, "min_span": 4.0, "max_sag_layers": 0.8},
    "curved_bottoms": {"shells": 0, "max_angle": 10.0, "min_area": 10.0},  # shells: 0 off, -1 auto (with supports)
    "waves": {"mode": "off", "amplitude": 0.4, "wavelength": 30.0, "pattern": "waves", "direction": 45.0,
              "start_height": 1.0, "max_thickness_ratio": 1.6},  # mode: off | top | infill | whole
    "cut_planes": {},  # object name -> {"size", "frame", "planes": [...]} (the Cut planes tool)
    "objects": {},  # object name -> its own settings from the plugin window (only what differs from these)
}

#: settings every object shares: the print head and the limits are the printer's
GLOBAL_ONLY = ("clearance", "head_check", "max_print_height", "travel_lift", "max_segment", "cut_planes", "objects")

_MODE_ALIASES = {"slant": "tilted", "slanted": "tilted", "segments": "tilted", "segment": "tilted",
                 "multiplanar": "tilted", "tilt": "tilted", "tilted_layers": "tilted", "flat": "planar",
                 "cone": "conical", "conic": "conical", "tops": "curved_tops", "curved": "curved_tops",
                 "curvedtops": "curved_tops", "curved-tops": "curved_tops", "conform": "conformal",
                 "conformal_layers": "conformal", "morph": "conformal"}
_KEY_ALIASES = {"dir": "direction", "start": "start_height", "layers": "shells", "angle_max": "max_angle"}
#: keys of older versions with no meaning now (the head library, the 3D-toolpath backend)
_DROPPED = ("head", "backend", "collision_check")


def merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def normalize_mode(mode) -> str:
    m = str(mode or "off").strip().lower().replace(" ", "_")
    m = _MODE_ALIASES.get(m, m)
    if m not in MODES:
        raise ValueError(f"unknown non-planar mode {mode!r}; use one of {', '.join(MODES)}")
    return m


def load(raw: str | dict | None) -> dict:
    """The effective settings: the defaults with ``raw`` (JSON or a dict) on top.
    Older settings load: slant/segments -> tilted, ``collision_check: false`` ->
    head check off, the head library and the backend are ignored."""
    data = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else {})
    if not isinstance(data, dict):
        data = {}
    cfg = merge(DEFAULTS, {k: v for k, v in data.items() if k not in _DROPPED})
    cfg["mode"] = normalize_mode(cfg.get("mode"))
    hc = str(data.get("head_check") or "").strip().lower()
    cfg["head_check"] = hc if hc in HEAD_CHECKS else ("off" if data.get("collision_check") is False else "warn")
    if not isinstance(cfg.get("cut_planes"), dict):
        cfg["cut_planes"] = {}
    objs = cfg.get("objects") if isinstance(cfg.get("objects"), dict) else {}
    cfg["objects"] = {}
    for name, own in objs.items():
        if not isinstance(own, dict):
            continue
        own = {k: v for k, v in own.items() if k not in GLOBAL_ONLY}
        if "mode" in own:
            own["mode"] = normalize_mode(own["mode"])
        if own:
            cfg["objects"][str(name)] = own
    return cfg


def own_settings(cfg: dict, name: str | None) -> dict:
    """An object's own settings from the plugin window ({} when it has none)."""
    own = (cfg.get("objects") or {}).get(name) if name is not None else None
    return {k: v for k, v in own.items() if k not in GLOBAL_ONLY} if isinstance(own, dict) else {}


@dataclass
class Directive:
    kind: str  # a mode, or cut | block | enforce
    params: dict = field(default_factory=dict)
    volume_name: str = ""


_PREFIX = re.compile(r"^\s*(np|nonplanar|non-planar)\s*[:_ ]\s*", re.IGNORECASE)
_KINDS = MODES + ("cut", "block", "enforce")


def parse_directive(name: str) -> Directive | None:
    """``"np:tilted angle=20 dir=90"`` -> Directive("tilted", {...}); None for other names."""
    m = _PREFIX.match(name or "")
    if not m:
        return None
    tokens = name[m.end():].replace(",", " ").split()
    if not tokens:
        return None
    raw_kind = tokens[0].lower()
    kind = _MODE_ALIASES.get(raw_kind, raw_kind)
    if kind not in _KINDS:
        return None
    params: dict = {}
    for tok in tokens[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip().lower()
            params[_KEY_ALIASES.get(k, k)] = _value(v.strip())
        elif tok.lower() in ("inward", "in"):
            params["outward"] = False
        elif tok.lower() in ("outward", "out"):
            params["outward"] = True
        else:
            params[tok.lower()] = True
    return Directive(kind, params, name)


def _value(v: str):
    low = v.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    return v


#: where a mode modifier's parameters go
_PARAMS_OF = {"curved_tops": "curved_tops", "tilted": "slant", "conical": "conical", "conformal": "conformal"}


def object_settings(cfg: dict, directives: list[Directive], name: str | None = None) -> dict:
    """One object's settings: the global ones, its own from the plugin window on top,
    and its ``np:`` modifiers on top of those."""
    out = copy.deepcopy(cfg)
    own = own_settings(cfg, name)
    if own:
        out = merge(out, own)
        out["mode"] = normalize_mode(out.get("mode"))
    for d in directives:
        if d.kind in MODES:
            out["mode"] = d.kind
            key = _PARAMS_OF.get(d.kind)
            if key:
                out[key] = merge(out.get(key, {}), d.params)
    if any(d.kind == "cut" for d in directives) and out["mode"] != "off":
        out["mode"] = "tilted"  # an np:cut modifier is a cut plane: the object prints in tilted layers
    return out


def explicit_mode(directives: list[Directive], own: dict | None = None) -> str | None:
    """The mode chosen for this object, if any: by an ``np:`` modifier, else by its own
    settings in the plugin window (it wins over saved cut planes)."""
    mode = next((d.kind for d in directives if d.kind in MODES), None)
    if mode is None and own and own.get("mode"):
        mode = normalize_mode(own["mode"])
    return mode

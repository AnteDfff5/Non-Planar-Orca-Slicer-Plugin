"""The OrcaSlicer slicing-pipeline capability: glue between Orca and the core.

Steps used:

``posSlice``
    The object's mesh in Orca's slicing frame; then either the flat layers are
    cut back under curved tops, or every layer outline is replaced by its
    layer-space section of a layer field (tilted, conical, conformal, waves).
``posIroning``
    The last hook before Orca plans supports: each layer gets its *support
    view* (the part's real shape) for Orca's support step.
``posSupportMaterial``
    The outlines go back; the support checks are (re)built.
``posSimplifyPath``
    The first printed layer's box (to place each copy in the G-code), the
    object's notification; the outlines go back if the support step didn't run.
``psGCodePostProcess``
    The G-code rewrite (:mod:`.gcode`).

Orca acts only on ``FatalError`` while slicing (anything else is logged and
the slice goes on); at the G-code step a failure stops the export with its
message. Warnings reach the user through :func:`.notify.notify`.
"""

from __future__ import annotations

import math
import re
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Polygon

import orca

from . import config as cfgmod
from . import cutplanes, notes
from .collision import check_field_layers
from .curved_tops import CurvedTopsParams, CurvedTopsPlan, count_collisions, plan_curved_tops
from .fields import ConformalField, ConicalField, Field, SlantField, WaveField
from .gcode import PROCESSED_MARKER, GcodeRewriter, ObjectTransform, settings_from_config
from .geometry.mesh import Mesh, as_multipolygon
from .head import HeadEnvelope, head_from_clearance
from .notify import no_bytecode, notify, short, trace
from .planes import Segment, SegmentField, build_segment_field
from .regions import split_by_regions

Step = orca.slicing.Step

#: object key -> state, filled while slicing, read at export
REGISTRY: dict[str, "ObjectState"] = {}
SEQ = [0]  # slices counted: of two states that fit an object label equally well the newer wins
#: what the last slices did, for the settings window: object name -> planned (posSlice); the last G-code step
SEEN: dict[str, dict] = {}
LAST_GCODE: list = [None]


def slice_status() -> dict:
    """What Orca's last slices did with the plugin, per object (shown in the settings window)."""
    objs = []
    for name, seen in SEEN.items():
        st = next((s for s in REGISTRY.values() if s.name == name), None)
        objs.append({"name": name, "mode": st.mode if st is not None else "off", "planes": seen.get("planes", 0),
                     "time": seen.get("time", "")})
    return {"objects": objs, "gcode": LAST_GCODE[0]}


def _status_to_windows() -> None:
    """Tell open settings windows (on a short thread: never the UI from the slicing thread)."""
    def run():
        try:
            from .settings_panel import refresh_status

            refresh_status()
        except Exception:
            pass

    import threading

    threading.Thread(target=run, name="nonplanar-status", daemon=True).start()
#: object name -> the warnings last shown for it (re-slicing with nothing new shows nothing again)
_SHOWN: dict[str, str] = {}
#: live capabilities (the Cut planes tool reads the main settings through them)
INSTANCES: list = []


class Refused(ValueError):
    """A designed refusal: the object prints flat and the user gets a warning."""


@dataclass
class ObjectState:
    key: str
    name: str
    mode: str  # off | planar | curved_tops | tilted | conformal | conical | waves (what it prints as)
    raft: float = 0.0  # print_z - object-frame z
    layer_print_z: list[float] = field(default_factory=list)
    layer_field: Field | None = None
    plan: CurvedTopsPlan | None = None
    bottom_plan: object | None = None
    first_layer_bbox: tuple | None = None
    first_layer_z: float | None = None
    warnings: list[str] = field(default_factory=list)
    conformal_steps: tuple | None = None  # (notes, masks) held until the conformal top shells are planned
    skin_retyped: int = 0  # infill areas under the curved shells re-typed at posPrepareInfill
    bridge_air: dict = field(default_factory=dict)
    bridge_params: object | None = None
    wave: object | None = None
    wave_mode: str = "off"
    model_id: str | None = None
    seq: int = 0
    plate_models: frozenset | None = None  # model object ids of the plate this was sliced with
    frame: tuple | None = None  # (instance 3x3, object origin in the slicing frame), for saved cut planes
    world_xy: list = field(default_factory=list)  # the slicing frame's origin on the plate, per instance
    top: float = 0.0  # part height (object frame)
    mesh: Mesh | None = None  # field modes: for the support checks
    solid: object | None = None  # mesh.SolidColumns: support inside the part
    support_need: object | None = None  # support.SupportNeed: support holding nothing up
    support_key: tuple | None = None  # the support settings the checks were built for
    support_view_pending: bool = False  # sliced in this pass: the support view goes in after ironing
    support_saved: list | None = None  # the layer outlines while the support view is in
    support_real_shape: bool | None = None  # were Orca's supports last planned on the real shape?
    support_flat: bool = False  # ...flat, printed in the flat base layers?
    support_reslice: bool = False  # ...flat and re-sliced into the tilted layers (tree supports)?
    support_interleave: bool = False  # ...flat at Orca's heights, each piece before our layers reach it?


# ----------------------------------------------------------------- utilities
def _scale() -> float:
    return orca.slicing.unscale(1)  # mm per scaled unit


def getter(ctx, obj=None):
    """``config_value`` asking the object first (settings changed for one object), then the print."""

    def get(key):
        if obj is not None:
            try:
                v = obj.config_value(key)
            except Exception:
                v = None
            if v is not None and str(v) != "":
                return v
        return ctx.config_value(key)

    return get


def _on(get, key) -> bool:
    return str(get(key) or "0").strip().lower() in ("1", "true")


def _num(get, key, default=0.0, nozzle=None) -> float:
    v = get(key)
    if v is None or str(v).strip() == "":
        return default
    s = str(v).split(",")[0].strip()
    try:
        if s.endswith("%"):
            return float(s[:-1]) / 100.0 * (nozzle or 1.0)
        return float(s)
    except ValueError:
        return default


def expolygon_to_shapely(ex) -> Polygon:
    sc = _scale()
    contour = np.asarray(ex.contour.as_array(), dtype=float) * sc
    holes = [np.asarray(h.as_array(), dtype=float) * sc for h in ex.holes]
    p = Polygon(contour, [h for h in holes if len(h) >= 3])
    return p if p.is_valid else shapely.make_valid(p)


def shapely_to_expolygons(geom) -> list:
    sc = _scale()
    out = []
    for p in as_multipolygon(geom).geoms:
        ext = np.asarray(p.exterior.coords)[:-1]
        if p.is_empty or p.area < 1e-6 or len(ext) < 3:
            continue
        holes = [np.round(np.asarray(r.coords)[:-1] / sc).astype(np.int64) for r in p.interiors if len(r.coords) > 3]
        out.append(orca.host.ExPolygon(np.round(ext / sc).astype(np.int64), holes))
    return out


def object_mesh(print_object) -> tuple[Mesh, list, np.ndarray]:
    """The model parts of a PrintObject in its slicing frame (XY box as Orca's,
    bottom at z = 0): (mesh, [(volume name, mesh, volume)], shift)."""
    mo = print_object.model_object()
    trafo = np.asarray(print_object.trafo(), dtype=np.float64)
    parts, named = [], []
    for vol in mo.volumes():
        tm = vol.mesh()
        m = Mesh(np.asarray(tm.vertices(), dtype=np.float64), np.asarray(tm.triangles(), dtype=np.int64))
        m = m.transformed(trafo @ np.asarray(vol.matrix(), dtype=np.float64))
        if vol.is_model_part():
            parts.append(m)
        named.append((vol.name, m, vol))
    mesh = Mesh.concat(parts)
    lo, hi = mesh.bounds
    bb, sc = print_object.bounding_box(), _scale()
    shift = np.array([0.5 * (bb[0] + bb[2]) * sc - 0.5 * (lo[0] + hi[0]),
                      0.5 * (bb[1] + bb[3]) * sc - 0.5 * (lo[1] + hi[1]), -lo[2]])
    return mesh.translated(*shift), [(n, m.translated(*shift), v) for n, m, v in named], shift


def _is_negative(vol) -> bool:
    try:
        return bool(vol.is_negative_volume())
    except Exception:
        return False


def _shadow(mesh: Mesh):
    return shapely.MultiPoint(mesh.vertices[:, :2]).convex_hull if len(mesh.vertices) else None


def _union_shadows(named, test):
    out = None
    for name, m, vol in named:
        if test(name, vol):
            s = _shadow(m)
            out = s if out is None else out.union(s)
    return out


def cut_from_modifier(name: str, mesh: Mesh) -> Segment:
    """A cut plane from an ``np:cut`` modifier: its thinnest axis is the normal, its shadow the footprint."""
    v = mesh.vertices
    c = v.mean(axis=0)
    n = np.linalg.eigh(np.cov((v - c).T))[1][:, 0]
    return Segment(origin=tuple(c), normal=tuple(n if n[2] >= 0 else -n), footprint=_shadow(mesh), name=name)


def head_for(eff) -> HeadEnvelope | None:
    """The measured print head (None: envelope radius 0, no head model)."""
    return head_from_clearance(eff.get("clearance"))


# --------------------------------------------------------------- capability
class NonPlanarCapability(orca.slicing.SlicingPipelineCapabilityBase):
    def __init__(self):
        super().__init__()
        self.reslice_thread = None  # the preset write that makes Orca slice again (support-only re-runs)
        INSTANCES.append(self)
        del INSTANCES[:-4]

    def get_name(self):
        return "Non-planar"

    def get_default_config(self):
        return cfgmod.DEFAULTS

    def has_config_ui(self):
        return True

    def get_config_ui(self):
        try:
            from .settings_panel import page_for_dialog

            return page_for_dialog(self._config())
        except Exception:  # Orca falls back to its JSON editor
            return ""

    def execute(self, ctx):
        step = ctx.step
        heavy = step in (Step.posSlice, Step.posSupportMaterial, Step.psGCodePostProcess)
        t0, what = time.monotonic(), _step_label(step, ctx)
        if heavy:
            trace(f"{what}: started")
        try:
            with no_bytecode():
                return self._execute(ctx, step)
        except Exception as exc:  # never take Orca down with us
            # while slicing only FatalError stops Orca (anything else leaves a half-converted object);
            # at the G-code step either stops the export with the message
            status = orca.PluginResult.RecoverableError if step == Step.psGCodePostProcess else orca.PluginResult.FatalError
            return orca.ExecutionResult.failure(status, f"non-planar: {type(exc).__name__}: {exc}",
                                                traceback.format_exc(limit=6))
        finally:
            dt = time.monotonic() - t0
            if heavy or dt > 1.0:
                trace(f"{what}: {dt:.1f} s")

    def _execute(self, ctx, step):
        if step == Step.posSlice:
            return self._on_slice(ctx)
        if step == Step.posIroning:  # the last hook before Orca plans supports
            res = self._on_toolpaths(ctx, final=False)
            self._support_view_in(ctx)
            return res
        if step == Step.posSupportMaterial:
            return self._on_supports(ctx)
        if step == Step.posSimplifyPath:  # never export with the support view in
            self._support_view_out(ctx, late=True)
            return self._on_toolpaths(ctx, final=True)
        if step == Step.posPrepareInfill:
            return self._on_prepare_infill(ctx)
        if step in (Step.posInfill, Step.posContouring):
            return self._on_toolpaths(ctx, final=False)
        if step == Step.psGCodePostProcess:
            return self._on_gcode(ctx)
        return orca.ExecutionResult.success()

    def _config(self, ctx=None) -> dict:
        """The settings: what the Non-planar window saved in the process preset being sliced
        (read from the slice itself, whatever plugin key Orca filed it under), else the plugin's
        own (Plugins > Configure). Settings that can't be read give the defaults with ``_error``
        set: slicing stops with that message."""
        raw = None
        if ctx is not None:
            try:
                from . import presetstore

                data = presetstore.decode(ctx.config_value(presetstore.KEY))
                entry = presetstore.our_entry(data) if isinstance(data, list) else None
                if entry and isinstance(entry.get("cap_config"), dict):
                    raw = entry["cap_config"]
            except Exception:
                raw = None
            self._ctx_raw = raw
        else:
            raw = getattr(self, "_ctx_raw", None)
        if raw is None:
            try:
                raw = self.get_config()
            except Exception:
                raw = "{}"
        try:
            return cfgmod.load(raw)
        except (ValueError, TypeError) as exc:
            cfg = cfgmod.load(None)
            cfg["_error"] = f"the Non-planar settings can't be read ({exc}); fix them in the Non-planar settings panel"
            return cfg

    # ------------------------------------------------------------ posSlice
    def _on_slice(self, ctx):
        obj = ctx.object
        if obj is None:
            return orca.ExecutionResult.success()
        cfg = self._config(ctx)
        if cfg.get("_error"):
            return orca.ExecutionResult.failure(orca.PluginResult.FatalError, "non-planar: " + cfg["_error"])
        mo = obj.model_object()
        key = f"{mo.name}#{obj.id()}"
        directives = [d for d in (cfgmod.parse_directive(v.name) for v in mo.volumes()) if d is not None]
        own = cfgmod.own_settings(cfg, mo.name)
        eff = cfgmod.object_settings(cfg, directives, mo.name)
        eff["_planes"], notes_ = _planes_in_use(cfg, mo.name, eff, directives)
        n_planes = len([p for p in ((eff["_planes"] or {}).get("planes") or []) if isinstance(p, dict) and p.get("enabled", True) is not False])
        SEEN[mo.name] = {"planes": n_planes, "time": time.strftime("%H:%M")}
        REGISTRY.pop(key, None)
        plate = _plate_models(ctx)
        _forget_earlier(mo, key, plate)
        if eff["mode"] == "off":
            if cfg.get("mode") == "off" and cfgmod.explicit_mode(directives, own) is None and not _OFF_NOTED:
                _OFF_NOTED.append(True)  # once per session: the plugin is selected, but no mode was picked
                notify("Non-planar is Off, so this prints flat. Press Space, run Non-planar settings and pick a mode "
                       "(or save cut planes in the Cut planes tool).", warning=False)
            return orca.ExecutionResult.skipped("non-planar: off for this object")
        layers = obj.layers()
        if not layers:
            return orca.ExecutionResult.success()
        mesh, named, shift = object_mesh(obj)
        l0 = layers[0]
        SEQ[0] += 1
        st = ObjectState(key=key, name=mo.name, mode=eff["mode"], raft=float(l0.print_z - l0.slice_z - 0.5 * l0.height),
                         layer_print_z=[float(L.print_z) for L in layers], model_id=_model_id(mo), seq=SEQ[0],
                         plate_models=plate[0] if plate else None, warnings=notes_,
                         top=float(mesh.bounds[1][2]) if len(mesh.vertices) else 0.0, first_layer_z=float(l0.print_z))
        try:
            trafo = np.asarray(obj.trafo(), dtype=np.float64)
            st.frame = (trafo[:3, :3], trafo[:3, 3] + shift)
        except Exception:
            st.frame = None
        st.world_xy = _world_xy(mo, shift)
        if float((eff.get("clearance") or {}).get("envelope_radius", 40.0) or 0) <= 0 and eff["head_check"] != "off":
            eff["head_check"] = "off"
            st.warnings.append("measured clearance has envelope radius 0: head collision check is off")
        get = getter(ctx, obj)
        try:
            self._plan_object(obj, layers, mesh, named, eff, st, get)
        except Refused as exc:  # nothing was changed yet: print this object flat and say so
            st.mode, st.layer_field, st.plan, st.bottom_plan = "off", None, None, None
            st.warnings.append(f"{exc}; {mo.name!r} prints with flat layers")
        REGISTRY[key] = st
        msg = "; ".join(st.warnings) if st.warnings else "ok"
        return orca.ExecutionResult.success(f"non-planar {st.mode}: {msg}")

    def _plan_object(self, obj, layers, mesh, named, eff, st, get):
        mode = eff["mode"]
        w = eff.get("waves") or {}
        st.wave_mode = str(w.get("mode", "off")).lower()
        if st.wave_mode != "off":
            from .waves import WavePattern

            lo, hi = mesh.bounds
            st.wave = WavePattern(amplitude=float(w.get("amplitude", 0.4)), wavelength=float(w.get("wavelength", 30.0)),
                                  pattern=str(w.get("pattern", "waves")).lower(), direction=float(w.get("direction", 45.0)),
                                  center=(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])))
        if st.wave_mode == "whole":
            if mode in ("planar", "curved_tops"):
                if mode == "curved_tops":
                    st.warnings.append("whole-object waves replace curved tops for this object")
                st.mode = mode = "waves"
            else:
                st.warnings.append(f"whole-object waves can't be combined with {mode}; using {mode} only")
                st.wave_mode = "off"
        if mode == "curved_tops":
            self._curved_tops(layers, mesh, named, eff, st, get)
        elif mode != "planar":
            self._field_slice(layers, mesh, named, eff, st, get)
        nb = int((eff.get("curved_bottoms") or {}).get("shells", 0) or 0)
        if nb and st.layer_field is None and st.mode in ("planar", "curved_tops"):
            self._curved_bottoms(layers, mesh, named, eff, st, get, nb)
        if st.layer_field is not None and st.wave_mode in ("top", "infill"):
            st.warnings.append(f"{st.wave_mode} waves are not applied to {st.mode} layers")
            st.wave_mode = "off"
        b = eff.get("bridges") or {}
        if b.get("enabled") and st.layer_field is None:
            from .bridges import BridgeParams

            st.bridge_params = BridgeParams(sag_ratio=float(b.get("sag_ratio", 1 / 80)), min_span=float(b.get("min_span", 4.0)),
                                            max_sag_layers=float(b.get("max_sag_layers", 0.8)),
                                            max_segment=min(float(eff.get("max_segment", 0.5)), 0.5))
        if st.mode == "planar" and st.wave_mode == "off" and not nb and st.bridge_params is None:
            st.warnings.append("Flat + extras with no extra turned on: this prints exactly like Off. Turn on curved "
                               "bottoms, waves or catenary bridges in the settings (Layers tab, Extras)")

    # -------------------------------------------------------- curved tops
    def _curved_tops_params(self, c, eff, st, get, collision_check=None) -> CurvedTopsParams:
        nozzle, lh = _num(get, "nozzle_diameter", 0.4), _num(get, "layer_height", 0.2)
        return CurvedTopsParams(
            shells=int(c["shells"]), thickness=lh, max_angle=float(c["max_angle"]), min_angle=float(c["min_angle"]),
            min_area=float(c["min_area"]), resolution=float(c["resolution"]),
            line_width=float(c.get("line_width") or 0) or _num(get, "top_surface_line_width", 0.0, nozzle) or nozzle * 1.05,
            fill_angle=float(c["fill_angle"]), perimeters=int(c["perimeters"]),
            collision_check=(eff["head_check"] == "avoid") if collision_check is None else collision_check,
            max_segment=min(float(eff.get("max_segment", 0.5)), 0.5),
            ironing=bool(c.get("ironing", False)), top_flow=float(c.get("top_flow", 1.0)),
            flow_by_slope=tuple(float(v) for v in (c.get("flow_by_slope") or [1.0] * 5)),
            slope_lift=bool(c.get("slope_lift", False)), tip_diameter=float(c.get("tip_diameter", 0.0) or 0.0),
            nozzle_diameter=nozzle, top_pattern=str(c.get("top_pattern", "auto")).lower(),
            continuous=bool(c.get("continuous", False)),
            wave_dz=st.wave.top_dz(lh) if (st.wave is not None and st.wave_mode == "top") else None)

    def _conformal_top_shells(self, layers, mesh_phi, fld, named, eff, st, get, mesh=None):
        """Conformal layers finished with curved top shells. In layer space the conformal layers are flat,
        so the curved tops planner runs there unchanged on the part as the layers see it: its cuts trim the
        conformal layers under the shells, and its shells go back to real heights through the field (their
        plastic follows the real thickness). The top is then one continuous surface, also where it is
        steeper than the layers may lean."""
        from .gcode.motion import bead_ratio

        p = eff["conformal"]
        c = dict(eff["curved_tops"])
        c["shells"] = int(p["top_shells"])
        if float(p.get("top_max_angle") or 0) > 0:
            c["max_angle"] = float(p["top_max_angle"])
        params = self._curved_tops_params(c, eff, st, get, collision_check=False)
        if mesh is not None:  # the shells lie a full thickness apart on the real top, not the eased one
            from dataclasses import replace as _replace

            params = _replace(params, spacing_slope=lambda grid: _top_slope(mesh, grid))
        block = _union_shadows(named, lambda n, v: _is_negative(v) or _kind(n) == "block")
        tops = np.array([L.print_z for L in layers]) - st.raft
        heights = np.array([L.height for L in layers])
        plan = plan_curved_tops(mesh_phi, tops, heights, params, head=None, block=block)
        held, masks = st.conformal_steps or ([], {})
        st.conformal_steps = None
        if plan.empty:
            st.warnings.extend(held)
            st.warnings.append("conformal: no top found to finish with curved shells")
            return
        stepped, foot = masks.get("stepped"), masks.get("foot")
        if held and stepped is not None and stepped.any() and foot is not None and foot.any():
            from .geometry.raster import sample

            X, Y = fld.grid.centers()
            cov = np.asarray(sample(plan.region.astype(float), plan.grid, X[stepped], Y[stepped], fill=0.0)) >= 0.5
            left = float((~cov).sum()) / float(foot.sum())
            if left > 0.02:  # the steps the shells don't cover
                st.warnings.append(
                    f"conformal: the curved top shells leave {100 * left:.0f} % of the top, where it is steeper than "
                    "they may lean (Steepest top shell, conformal.top_max_angle): the top ends in steps there "
                    "(lines on the top surface)")
        _apply_cuts(layers, plan.layer_cuts)
        steep = 0.0
        for shell in plan.shells:
            for path in shell.paths:
                pts = np.asarray(path.points, dtype=float)
                z = np.asarray(fld.z_of(pts[:, 0], pts[:, 1], pts[:, 2]), dtype=float)
                tf = np.asarray(fld.thickness_factor(pts[:, 0], pts[:, 1], z), dtype=float)
                path.points = np.column_stack([pts[:, 0], pts[:, 1], z])
                if len(tf) > 1:
                    mid = 0.5 * (tf[1:] + tf[:-1])
                    path.flow = np.asarray(path.flow, dtype=float) * np.asarray(
                        bead_ratio(mid, shell.thickness, shell.width), dtype=float)
                    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
                    ok = seg > 1e-6
                    if ok.any():
                        steep = max(steep, float(np.degrees(np.arctan(np.max(np.abs(np.diff(z))[ok] / seg[ok])))))
        st.plan = plan
        st.warnings.extend(plan.warnings)
        msg = f"conformal: the top is finished with {int(p['top_shells'])} curved shell(s), up to {steep:.0f}\u00b0"
        try:
            head = head_for(eff) if eff["head_check"] != "off" else None
            clear = head.min_max_slope_deg(gap=0.2, reach=30.0, samples=36) if head is not None else None
        except Exception:
            clear = None
        if clear is not None and steep > clear + 1.0:
            msg += (f"; your print head clears {clear:.0f}\u00b0 on its worst side: lower the steepest shell slope "
                    "(conformal.top_max_angle) if it may touch")
        st.warnings.append(msg)

    def _curved_tops(self, layers, mesh, named, eff, st, get):
        params = self._curved_tops_params(eff["curved_tops"], eff, st, get)
        block = _union_shadows(named, lambda n, v: _is_negative(v) or _kind(n) == "block")  # never over a hole
        enforce = _union_shadows(named, lambda n, v: _kind(n) == "enforce")
        tops = np.array([L.print_z for L in layers]) - st.raft
        heights = np.array([L.height for L in layers])
        head = head_for(eff) if eff["head_check"] != "off" else None
        plan = plan_curved_tops(mesh, tops, heights, params, head=head if params.collision_check else None,
                                enforce=enforce, block=block)
        st.plan = plan
        st.warnings.extend(plan.warnings)
        if head is not None and not params.collision_check and not plan.empty:
            try:
                n = count_collisions(plan, tops, head, params)
            except Exception as exc:  # advisory
                n = 0
                st.warnings.append(f"head check skipped: {exc}")
            if n:
                st.warnings.append(f"the print head may touch the curved top in {n} small areas ({head.name}); "
                                   "printed as asked. Set the head check to avoid to keep those areas flat")
        _apply_cuts(layers, plan.layer_cuts)
        if plan.empty:
            st.warnings.append("no curved top found")

    def _curved_bottoms(self, layers, mesh, named, eff, st, get, nb):
        from .bottoms import BottomParams, plan_curved_bottoms

        bcfg = eff.get("curved_bottoms") or {}
        supports = _on(get, "enable_support")
        if nb < 0:  # automatic: only over supports, on gentle undersides
            if not supports:
                st.warnings.append("curved bottoms (Automatic) work over supports, and Support is off: none planned. "
                                   "Turn Support on, or pick a number of shells")
                return
            nb, max_angle = 2, 10.0
        else:
            max_angle = float(bcfg.get("max_angle", 10.0))
            if not supports:
                st.warnings.append("curved bottoms without supports: the shells hang in the air under overhangs")
        nozzle = _num(get, "nozzle_diameter", 0.4)
        lw = _num(get, "bottom_surface_line_width", 0.0, nozzle) or _num(get, "top_surface_line_width", 0.0, nozzle) or nozzle * 1.05
        params = BottomParams(shells=nb, thickness=_num(get, "layer_height", 0.2), max_angle=max_angle,
                              min_area=float(bcfg.get("min_area", 10.0)), line_width=lw,
                              collision_check=eff["head_check"] == "avoid")
        tops = np.array([L.print_z for L in layers]) - st.raft
        plan = plan_curved_bottoms(mesh, tops, np.array([L.height for L in layers]), params,
                                   head=head_for(eff) if params.collision_check else None,
                                   block=_union_shadows(named, lambda n, v: _is_negative(v)))
        st.warnings.extend(plan.warnings)
        if not plan.empty:
            st.bottom_plan = plan
        elif not plan.warnings:
            st.warnings.append(f"curved bottoms: no curved underside found (gentler than {max_angle:g} deg, "
                               f"away from the bed, at least {params.min_area:g} mm2)")

    # ------------------------------------------------------ field layers
    def _field_slice(self, layers, mesh, named, eff, st, get):
        if _on(get, "spiral_mode"):
            st.warnings.append("spiral vase mode is not compatible with non-planar layers: printing planar")
            st.mode = "off"
            return
        try:
            fld = self._build_field(eff, mesh, named, layers, st, get)
        except Refused:
            raise
        except ValueError as exc:  # a fit or a plane the part can't use
            raise Refused(str(exc)) from exc
        if fld is None:
            return
        st.warnings.extend(notes.max_tilt_warnings(eff, st.mode, fld))
        st.warnings.extend(notes.tip_rub_warnings(eff, st.mode, fld, _num(get, "nozzle_diameter", 0.4)))
        notes.check_thickest_layer(fld, mesh, [float(L.height) for L in layers], _num(get, "nozzle_diameter", 0.4), st)
        if eff["head_check"] != "off":
            try:
                head = head_for(eff)
                if head is not None:
                    hits = check_field_layers(mesh, fld, [float(L.print_z) - st.raft for L in layers], head, res=0.5,
                                              active_from=notes.field_active_from(fld, mesh))
                    if hits:
                        st.warnings.append(f"the print head may touch the print from {min(h[0] for h in hits):.1f} mm "
                                           f"up ({head.name}); check the preview, or tilt less")
                    else:
                        self._check_tilt(head, get, fld, st)
            except Exception as exc:  # the scan is advisory
                st.warnings.append(f"collision scan skipped: {exc}")
        # every new outline first, then write them: a failure can't leave half an object in layer space
        snap = _region_snapshot(layers)  # parts, modifiers, painted colours: Orca's own regions
        tops = np.array([float(L.print_z) - st.raft for L in layers])
        slicer = fld.slicer(mesh, max_edge=1.0)
        negatives = [m for name, m, vol in named if _is_negative(vol)]
        neg_slicer = fld.slicer(Mesh.concat(negatives), max_edge=1.0) if negatives else None
        start = notes.field_active_from(fld, mesh)
        new, empty_bottom, first_found = [], 0, None
        for layer in layers:
            phi = float(layer.slice_z)
            if phi < start:
                continue  # identical to planar: keep Orca's slices (elephant foot, XY compensation)
            geom = slicer.slice(phi)
            if neg_slicer is not None and not geom.is_empty:
                hole = neg_slicer.slice(phi)
                if not hole.is_empty:
                    geom = as_multipolygon(geom.difference(hole))
            parts = [geom]
            if snap is not None:
                try:
                    parts = split_by_regions(geom, phi, fld, snap, tops, len(layer.regions()))
                except Exception as exc:  # geometry trouble in one layer: all to the first region there
                    if not any(w.startswith("regions: one layer") for w in st.warnings):
                        st.warnings.append(f"regions: one layer or more printed with one region's settings ({exc})")
            new.append((layer, [shapely_to_expolygons(g) if g is not None else [] for g in parts]))
            if not first_found:
                if geom.is_empty:
                    empty_bottom += 1
                else:
                    first_found = (phi, geom)
        if empty_bottom and new and new[0][0] is layers[0]:
            w = notes.empty_bottom_warning(fld, mesh, empty_bottom, first_found)
            if w:
                st.warnings.append(w)
        st.layer_field = fld
        for layer, per_region in new:
            for k, r in enumerate(layer.regions()):
                ex = per_region[k] if k < len(per_region) else []
                if ex:
                    r.slices.set(ex, orca.host.SurfaceType.stInternal)
                else:
                    r.slices.clear()
            layer.make_slices()
        if st.mode == "conformal" and int((eff.get("conformal") or {}).get("top_shells", 0) or 0) > 0 \
                and getattr(slicer, "mesh_phi", None) is not None:
            self._conformal_top_shells(layers, slicer.mesh_phi, fld, named, eff, st, get, mesh)
        if st.conformal_steps is not None:  # no top shells planned after all
            st.warnings.extend(st.conformal_steps[0])
            st.conformal_steps = None
        if snap is not None:
            st.warnings.append("parts, modifiers and painted colours follow the tilted layers "
                               "(each point keeps the region it has at its height; boundaries to about 0.3 mm)")
        if getattr(slicer, "overlaps", None):
            st.warnings.append(f"cut segments overlap other material in {len(slicer.overlaps)} layer(s); "
                               "shrink the np:cut footprint")
        st.mesh = mesh
        _support_checks(st, get)
        st.support_view_pending = True

    def _build_field(self, eff, mesh, named, layers, st, get) -> Field | None:
        mode = st.mode
        top = float(layers[-1].print_z) - st.raft
        if mode == "tilted":
            fld = self._segment_field(eff, mesh, named, top, st, get)
            if fld is not None or st.mode == "off":
                return fld
            p = eff["slant"]  # no cut: the whole part tilts
            return SlantField(start=float(p["start_height"]), angle=float(p["angle"]),
                              direction=float(p["direction"])).fit(mesh, float(p.get("max_thickness_ratio", 1.6)))
        if mode == "conical":
            p = eff["conical"]
            lo, hi = mesh.bounds
            center = p.get("center") or (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]))
            return ConicalField(start=float(p["start_height"]), angle=float(p["angle"]),
                                center=(float(center[0]), float(center[1])),
                                outward=bool(p.get("outward", True))).fit(mesh, float(p.get("max_thickness_ratio", 1.6)))
        if mode == "waves":
            w = eff.get("waves") or {}
            return WaveField(start=float(w.get("start_height", 1.0)), wave=st.wave).fit(
                mesh, float(w.get("max_thickness_ratio", 1.6)))
        if mode == "conformal":
            p = eff["conformal"]
            sh = p.get("start_height")
            build = dict(start=None if sh in (None, "", "auto") else float(sh), max_angle=float(p.get("max_angle", 25.0)),
                         max_thickness_ratio=float(p.get("max_thickness_ratio", 1.6)),
                         min_thickness_ratio=float(p.get("min_thickness_ratio", 0.5)), top=top)
            fld = ConformalField.build(mesh, **build)
            try:  # the hint helps with the head check off too
                head = head_for(eff)
                head_slope = head.min_max_slope_deg(samples=36) if head is not None else None
            except Exception:
                head_slope = None
            masks: dict = {}
            held = notes.conformal_warnings(fld, mesh, _num(get, "layer_height", 0.2), head_slope, build, masks)
            if int(p.get("top_shells", 0) or 0) > 0:
                st.conformal_steps = (held, masks)  # the top shells may cover the steps: see _conformal_top_shells
            else:
                st.warnings.extend(held)
            return fld
        raise ValueError(f"unsupported mode {mode}")

    def _segment_field(self, eff, mesh, named, top, st, get) -> SegmentField | None:
        """Cut planes: np:cut modifiers, the Cut planes tool's planes, else automatic
        cuts for leaning branches. None when there are none (the whole part tilts)."""
        cuts = [cut_from_modifier(name, m) for name, m, vol in named if _kind(name) == "cut"]
        tool, refused = eff.get("_planes"), False
        if tool:
            lo, hi = mesh.bounds
            off = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]])
            lin, org = st.frame if st.frame is not None else (None, None)
            planes, problem = cutplanes.reframe(tool, lin, None if org is None else org - off, mesh.vertices - off)
            refused = problem is not None
            if problem:
                why = "when it had another size" if problem == "size" else "before it was tilted, mirrored or scaled"
                st.warnings.append(f"cut planes for {st.name!r} were placed {why}: open the Cut planes tool to check "
                                   "them; slicing without them")
            else:
                plans, w = cutplanes.plan_planes(mesh, planes, offset=tuple(off), max_tilt=notes.tilt_cap(eff), name="plane")
                st.warnings.extend(w)
                for p in plans:
                    if not p.segments and not p.disabled:
                        st.warnings.append(f"cut plane {p.index + 1} of {st.name!r} doesn't cut the part: not used")
                found = [seg for p in plans for seg in p.segments]
                cuts.extend(found)
                if found:
                    n = len([p for p in plans if p.segments])
                    st.warnings.append(f"{n} cut plane{'s' if n > 1 else ''} from the Cut planes tool")
        if not cuts and not refused and eff["segments"].get("auto", True):
            from .skeleton import auto_cuts

            cuts = auto_cuts(mesh, max_tilt=notes.tilt_cap(eff), min_lean=float(eff["segments"].get("min_lean", 10.0)))
            if cuts:
                st.warnings.append(f"{len(cuts)} automatic cut plane(s) for leaning branches")
        if not cuts:
            if refused:
                st.mode = "off"
            return None
        want = float(eff["segments"].get("max_thickness_ratio", 1.6))
        fld = build_segment_field(cuts, mesh, top=top, max_thickness_ratio=notes.HARD_THICKNESS_RATIO, prefer_ratio=want)
        if fld.c < 1.0 / want - 1e-6:
            lh = _num(get, "layer_height", 0.2)
            st.warnings.append(f"tilted layers are {1 / fld.c:.1f}x your layer height ({lh / fld.c:.2f} mm) to fit "
                               f"Orca's layer count; for {lh:g} mm tilted layers set the layer height to {lh * fld.c:.2f} mm")
        return fld

    def _check_tilt(self, head, get, fld, st):
        """A quick warning when layers lean further than the head clears the way they lean."""
        lh = _num(get, "layer_height", 0.2)
        if isinstance(fld, SegmentField):
            # a layer leaning towards (nx, ny) rises the other way: the head meets it on that side
            leans = [(s.tilt_deg, math.degrees(math.atan2(-s.layer_normal[1], -s.layer_normal[0]))
                      if abs(s.layer_normal[0]) + abs(s.layer_normal[1]) > 1e-9 else None) for s in fld.segments]
        elif isinstance(fld, SlantField):
            leans = [(float(fld.angle), float(fld.direction) + 180.0)]
        else:
            leans = [(fld.tilt_deg(), None)]
        for tilt, az in leans:
            allowed = head.max_slope_deg(az, gap=lh, reach=30.0) if az is not None else head.min_max_slope_deg(gap=lh, reach=30.0)
            if tilt > allowed + 0.5:
                st.warnings.append(f"layers lean {tilt:.0f} deg; the head ({head.name}) clears about {allowed:.0f} deg that way")
                return

    # ------------------------------------------------------------ supports
    def _on_supports(self, ctx):
        """Orca planned the object's supports (again). Turning supports on or
        changing their settings doesn't slice the object again, so the checks
        are (re)built here too."""
        obj = ctx.object
        st = _state_for(obj) if obj is not None else None
        if st is None or st.layer_field is None:
            return orca.ExecutionResult.success()
        get = getter(ctx, obj)
        real = self._support_view_out(ctx)
        _support_checks(st, get)
        note = ("supports were planned on the tilted layers, not on the part's real shape (support settings changed "
                "without slicing the object again): the plugin makes Orca slice it again; if the preview doesn't "
                "update, press Slice plate to slice it again")
        st.warnings = [w for w in st.warnings if w != note]
        if not real:
            st.support_flat = st.support_reslice = st.support_interleave = False  # whatever Orca planned now, it planned on the tilted layers
        if _on(get, "enable_support") and self._config()["supports"].get("real_shape", True):
            st.support_real_shape = real
            if not real and st.support_need is not None:
                st.warnings.append(note)
                notify(f"{st.name}: {note}")
                self._ask_full_reslice(st.name)
        return orca.ExecutionResult.success()

    def _ask_full_reslice(self, name: str) -> None:
        """Orca re-ran only its support step (support settings changed), so no plugin step ran before it and
        the supports were planned on the tilted layers. A changed value in the plugin's process-preset entry
        makes Orca slice the objects again from the start, and then they are planned on the real part.
        At most once per object every 30 s (never a loop)."""
        now = time.monotonic()
        if now - _RESLICE_ASKED.get(name, -1e9) < 30.0:
            return
        _RESLICE_ASKED[name] = now
        from . import presetstore

        def bump(cur):
            out = dict(cur or {})
            out["_reslice"] = int(out.get("_reslice", 0) or 0) + 1
            return out

        self.reslice_thread = presetstore.write_async(lambda: presetstore.update(bump, cfgmod.load(None)))

    def _support_view_in(self, ctx) -> None:
        """Just before Orca plans supports: each layer gets its support view,
        keeping the layer's own outlines to put back."""
        obj = ctx.object
        st = _state_for(obj) if obj is not None else None
        if st is None or not st.support_view_pending:
            return
        st.support_view_pending = False
        get = getter(ctx, obj)
        sup = self._config()["supports"]
        if (st.layer_field is None or st.mesh is None or st.support_need is None or st.support_saved is not None
                or not _on(get, "enable_support") or not sup.get("real_shape", True)):
            return
        from .support_view import flat_late_share, flat_lead, flat_view, real_view, support_view

        layers, saved = obj.layers(), []
        lh = _num(get, "layer_height", 0.2)
        phis = [float(L.slice_z) for L in layers]
        fld = st.layer_field
        note, flat_note, tree_note = "supports print in the tilted layers", "flat supports", "tree supports with cut planes"
        inter_note = "supports with cut planes"
        st.warnings = [w for w in st.warnings if not w.startswith((note, flat_note, tree_note, inter_note))]
        try:
            st.support_flat = st.support_reslice = st.support_interleave = False
            tree = "tree" in str(get("support_type") or "").lower()
            segments = isinstance(fld, SegmentField)
            if segments and sup.get("interleave", True):
                # Orca plans the supports on the real part, exactly as without cut planes; the rewrite prints
                # them flat at those heights, each piece just before the plugin's layers reach it
                st.support_reslice = st.support_interleave = True
                st.warnings.append(f"{inter_note}: planned on the part's real shape (the same supports as without the "
                                   "planes) and printed flat; above the planes each piece goes in just before the "
                                   "tilted layers reach its height")
            elif segments and sup.get("flat", False):
                late = flat_late_share(fld, st.support_need, 2.0 * lh)
                st.support_flat = late <= 0.002
                if st.support_flat:
                    st.warnings.append(f"{flat_note} (supports.flat): beside the low side of a tilted part they stand up "
                                       f"to {flat_lead(fld, st.mesh):.0f} mm taller than it while it prints; check that "
                                       "the print head clears them")
                else:
                    st.warnings.append(f"{note}: the tilted layers reach {100 * late:.0f} % of the surfaces that need "
                                       "support before flat supports could; a plane that falls towards the overhang "
                                       "lets them print flat")
            elif segments and tree and sup.get("reslice", True):
                # Orca plans the trees on the real part, exactly as without cut planes; the rewrite re-slices
                # all of them into the plugin's layers, a whole branch section at a time
                st.support_reslice = True
                st.warnings.append(f"{tree_note}: planned on the part's real shape, the same trees as without the "
                                   "planes; they print in the plugin's layers, like the part beside them")
            elif segments and tree:
                st.warnings.append(f"{tree_note}: above a plane the trees print in the tilted layers, and their branches "
                                   "move in layers that print nothing there, so they change shape at the plane; where a "
                                   "branch would start in the air the plugin prints a support column under it. Normal "
                                   "supports stay straight")
            if st.support_reslice:
                view = real_view(st.mesh, phis)
            elif st.support_flat:
                view = flat_view(fld, st.mesh, phis, st.support_need, lh)
            else:
                geoms = []
                for layer in layers:
                    polys = [expolygon_to_shapely(sf.expolygon) for r in layer.regions() for sf in r.slices.surfaces]
                    g = shapely.union_all(polys) if polys else None
                    geoms.append(None if g is None or g.is_empty else g)
                view = support_view(geoms, phis, fld, st.support_need, lh)
            for layer, g in zip(layers, view):
                regions = layer.regions()
                saved.append([[_copy_surface(sf) for sf in r.slices.surfaces] for r in regions])
                if regions:
                    regions[0].slices.set(shapely_to_expolygons(g) if g is not None else [], orca.host.SurfaceType.stInternal)
                    for r in regions[1:]:
                        r.slices.clear()
                layer.make_slices()
            st.support_saved = saved
        except Exception as exc:  # keep Orca's own plan rather than fail the slice
            st.support_saved = saved or None
            self._support_view_out(ctx)
            st.warnings.append(f"supports planned on the tilted layers ({type(exc).__name__}: {exc})")

    def _support_view_out(self, ctx, late: bool = False) -> bool:
        """Put the layer outlines back. True when they were out (Orca planned on the real shape)."""
        obj = ctx.object
        st = _state_for(obj) if obj is not None else None
        if st is None or st.support_saved is None:
            return False
        saved, st.support_saved = st.support_saved, None
        for layer, kept in zip(obj.layers(), saved):
            for r, surfaces in zip(layer.regions(), kept):
                r.slices.set(surfaces)
            layer.make_slices()
        if late:  # the support step didn't run in this pass after all
            st.support_real_shape, st.support_flat, st.support_reslice = False, False, False
            st.support_interleave = False
        return True

    # ------------------------------------------------------------ toolpaths
    def _on_prepare_infill(self, ctx):
        """The curved shells take the place of the top layers of Orca's top skin under them. Orca sees the
        layers cut back under the shells as a top and gives them a whole top skin of their own (a top surface
        and solid layers): the shells lay on it. Under the shells only the rest of Orca's skin stays solid
        (top shell layers less the shells, at least one, the lowest a bridge over the infill); the top
        surface there becomes solid infill and the layers below sparse infill, as with no cut."""
        obj = ctx.object
        st = _state_for(obj) if obj is not None else None
        if st is None or st.plan is None or st.plan.empty or not st.plan.layer_cuts:
            return orca.ExecutionResult.success()
        get = getter(ctx, obj)
        lh = _num(get, "layer_height", 0.2)
        k = int(_num(get, "top_shell_layers", 4))
        thick = _num(get, "top_shell_thickness", 0.0)
        if thick > 0 and lh > 0:
            k = max(k, int(math.ceil(thick / lh - 1e-6)))
        n = max((s.index for s in st.plan.shells), default=0)
        b = int(_num(get, "bottom_shell_layers", 3))
        bthick = _num(get, "bottom_shell_thickness", 0.0)
        if bthick > 0 and lh > 0:
            b = max(b, int(math.ceil(bthick / lh - 1e-6)))
        changed = skin_under_shells(obj.layers(), st.plan.layer_cuts, n, k, b)
        st.skin_retyped = changed
        return orca.ExecutionResult.success(f"non-planar: {changed} infill areas under the curved shells "
                                            f"re-typed (the shells are the top {n} of {k} top shell layers)")

    def _on_toolpaths(self, ctx, final: bool):
        obj = ctx.object
        st = _state_for(obj) if obj is not None else None
        if st is None:
            return orca.ExecutionResult.success()
        layers = obj.layers()
        if layers:
            # the first layer that prints (cut planes can leave the bottom layers empty): Orca labels an
            # object only in layers where it prints, and labels are matched by that layer's height
            first = next(((L, b) for L in layers for b in (_first_layer_bbox(L),) if b is not None), None)
            st.first_layer_bbox = first[1] if first else None
            if first:
                st.first_layer_z = float(first[0].print_z)
            if st.bridge_params is not None:
                st.bridge_air = _bridge_air(layers)
                note = "catenary bridges: Orca made no bridge over air in this object (nothing to curve)"
                if not st.bridge_air and note not in st.warnings:
                    st.warnings.append(note)
        if final and st.warnings:
            text = f"Non-planar, {st.name}:\n" + short(st.warnings)
            if _SHOWN.get(st.name) != text:
                _SHOWN[st.name] = text
                notify(text)
        return orca.ExecutionResult.success()

    # --------------------------------------------------------------- export
    def _on_gcode(self, ctx):
        cfg = self._config(ctx)
        if cfg.get("_error"):
            return orca.ExecutionResult.failure(orca.PluginResult.RecoverableError, "non-planar: " + cfg["_error"])
        states = [s for s in REGISTRY.values() if s.mode != "off"]
        if not states:
            return orca.ExecutionResult.skipped("non-planar: nothing to post-process")
        path = ctx.gcode_path
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if PROCESSED_MARKER in text[:4096]:  # Bambu profiles: Orca already ran us right after slicing
            return orca.ExecutionResult.skipped("non-planar: G-code already processed")
        if "; printing object " not in text:
            return orca.ExecutionResult.failure(
                orca.PluginResult.RecoverableError,
                "non-planar: the G-code has no object labels, so nothing was changed. "
                "Turn on Print settings > Others > Label objects and export again.")
        printed = set(re.findall(r"^;\s*printing object (.*) id:\d+ copy \d+\s*$", text, flags=re.M))
        states = [s for s in states if s.name in printed]  # other plates and removed objects keep their state
        if not states:
            return orca.ExecutionResult.skipped("non-planar: nothing to post-process")
        get = ctx.config_value
        if re.search(r"^;\s*(?:TYPE|FEATURE):\s*Support", text, flags=re.M | re.I):
            # supports in the file but no checks (an Orca that skipped the support step for us)
            for s in states:
                if s.layer_field is not None and s.mesh is not None and s.solid is None:
                    _support_checks(s, get, force=True)
        settings = settings_from_config(get)
        settings.max_segment = float(cfg.get("max_segment", 0.5))
        settings.travel_lift = max(settings.travel_lift, float(cfg.get("travel_lift", 0.6)))
        settings.max_print_height = float(cfg.get("max_print_height", 0.0) or 0.0)
        settings.support_columns = bool(cfg["supports"].get("columns", True))
        clear = cfg.get("clearance") or {}
        settings.head_radius = float(clear.get("envelope_radius", 40.0) or 40.0)
        settings.head_nozzle = float(clear.get("nozzle_height", 2.0) or 0.0)
        settings.gantry_height = float(clear.get("gantry_height", 0.0) or 0.0)
        sp = float(cfg["curved_tops"].get("speed") or 0)
        if sp > 0:
            settings.top_speed = sp
        rw = GcodeRewriter(settings, [object_transform(s, settings.z_offset) for s in states])
        out = rw.rewrite(text)
        if (rw.stats.get("support_in_air_mm") and "tree" in str(get("support_type") or "").lower()
                and any(isinstance(s.layer_field, SegmentField) and not s.support_reslice for s in states)):
            rw.warnings.append("tree supports with cut planes, planned on the tilted layers: branches that move in the "
                               "layers between a plane's flat and tilted parts start in the air at the plane; "
                               "supports.reslice plans them on the part's real shape")
        if any(s.wave is not None and s.wave_mode in ("top", "infill") and s.layer_field is None for s in states) \
                and not rw.stats.get("wave_moves"):
            rw.warnings.append("waves are on, but nothing was waved: Orca printed no top shells or sparse infill "
                               "for them")
        if any(s.bridge_params is not None and s.bridge_air for s in states) and not rw.stats.get("bridges_curved"):
            rw.warnings.append("catenary bridges are on, but no bridge line was curved: none spans the shortest "
                               "bridge length over air")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(out)
        warnings = list(dict.fromkeys(rw.warnings))
        summary = _summary(rw.stats)
        LAST_GCODE[0] = {"time": time.strftime("%H:%M"), "summary": summary, "objects": [s.name for s in states]}
        _status_to_windows()
        notify("Non-planar: " + summary + ("\n" + short(warnings) if warnings else ""), warning=bool(warnings))
        msgs = list(dict.fromkeys(warnings + [w for s in states for w in s.warnings]))
        return orca.ExecutionResult.success("non-planar: " + summary + ("; " + "; ".join(msgs) if msgs else ""))


_SUMMARY = (("bridges_curved", "{} bridge lines curved"), ("moves_clipped", "{} planar moves trimmed for curved bottoms"),
            ("wave_moves", "{} moves waved"), ("support_moves_dropped", "{} support moves inside the part left out"),
            ("flow_limited_moves", "{} thick-layer moves slowed to the filament's flow limit"),
            ("support_moves_unneeded", "{} support moves holding nothing up left out"),
            ("support_resliced_layers", "tree supports re-sliced into {} of the plugin's layers"),
            ("support_interleaved", "supports printed flat in {} pieces between the plugin's layers"),
            ("moves_lifted_by_check", "{} travels lifted over printed plastic by the final check"),
            ("filament_changes_added", "{} filament changes added (copies of Orca's) for support in its own filament"),
            ("filament_changes_left_out", "{} of Orca's filament changes left out: nothing of the object printed in "
                                          "that filament there any more"),
            ("lifts_before_printer_commands", "{} lifts over everything printed before the printer's own commands "
                                              "(macros, pauses: the plugin can't see where they move the nozzle)"),
            ("tower_layers_added", "{} prime tower layers added on top of Orca's for those changes (Orca's own purge "
                                   "and priming there)"),
            ("filament_purged_mm", "those changes purge {} mm of filament more into the chute than Orca's (Orca "
                                   "purges that on its prime tower; the plugin's changes have none)"),
            ("travels_retracted", "{} travels retracted that Orca didn't retract for (lifted off the layer or after "
                                  "left-out support, they'd string)"),
            ("support_pieces_other_filament", "{} support pieces printed with the filament loaded then: no filament "
                                              "change of Orca's to copy"),
            ("support_pieces_other_filament_two_nozzles", "{} support pieces printed with the filament loaded then: Orca "
                                                          "has no section of their filament in time, and the plugin adds "
                                                          "no filament changes on a printer with two nozzles (H2D)"),
            ("support_column_layers", "support columns in {} layers under support that would start in the air"))


def _summary(stats: dict) -> str:
    out = f"{int(stats['moves_remapped'])} moves remapped, {int(stats['shells_inserted'])} shells inserted"
    for key, text in _SUMMARY:
        if stats.get(key):
            out += ", " + text.format(int(stats[key]))
    return out


def _kind(name: str) -> str | None:
    d = cfgmod.parse_directive(name)
    return d.kind if d is not None else None


#: the "pick a mode" note was shown (once per session)
_OFF_NOTED: list = []
#: support-only re-runs answered with a full re-slice: object name -> when (time.monotonic)
_RESLICE_ASKED: dict = {}


def _planes_in_use(cfg, name, eff, directives) -> tuple[dict | None, list]:
    """The object's saved cut planes when they apply, and what to say about them.
    Planes are the object's own choice: they win over the global mode, but not
    over an np: mode modifier on it."""
    saved = cutplanes.saved_objects(cfg.get("cut_planes")).get(name)
    planes = [p for p in (saved.get("planes") or []) if isinstance(p, dict) and p.get("enabled", True) is not False] \
        if isinstance(saved, dict) else []
    if not planes or eff["mode"] == "off":
        return None, []
    explicit = cfgmod.explicit_mode(directives, cfgmod.own_settings(cfg, name))
    if explicit is not None and explicit != "tilted":
        by = f"its np:{explicit} modifier" if cfgmod.explicit_mode(directives) else f"its own mode in the plugin window ({explicit})"
        return None, [f"{name!r} has cut planes, but {by} wins: planes not used"]
    out = []
    if eff["mode"] in ("conformal", "conical", "planar"):
        out.append(f"{name!r} has cut planes from the Cut planes tool: printed in tilted layers, not {eff['mode']}. "
                   f"Remove its planes, or add an np:{eff['mode']} modifier, for {eff['mode']}")
    eff["mode"] = "tilted"
    return saved, out


def object_transform(st: ObjectState, z_offset: float) -> ObjectTransform:
    """What the G-code rewrite does with this object."""
    zs = st.raft + z_offset
    t = ObjectTransform(name=st.name, z_shift=zs, first_layer_bbox=st.first_layer_bbox, first_layer_z=st.first_layer_z,
                        world_xy=list(st.world_xy), seq=st.seq, z_top=st.top + zs if st.top > 0 else None)
    fld = st.layer_field
    if fld is not None:
        t.z_of = lambda x, y, zg: fld.z_of(x, y, np.asarray(zg, dtype=float) - zs) + zs
        t.flow_of = lambda x, y, zg: fld.thickness_factor(x, y, np.asarray(zg, dtype=float) - zs)
        t.phi_of = lambda x, y, zg: fld.phi(x, y, np.asarray(zg, dtype=float) - zs) + zs
        t.layer_slope = notes.layer_slope(fld)
        if isinstance(fld, SegmentField):
            t.z_of_owned = lambda x, y, zg, zown: fld.z_of(x, y, np.asarray(zg, dtype=float) - zs,
                                                           phi_own=np.asarray(zown, dtype=float) - zs) + zs
            if (st.support_flat or st.support_reslice) and st.support_real_shape:
                # supports planned on the part cut flat print in the flat base layers (re-sliced:
                # only under the cut planes; above them the rewrite prints them in the tilted layers)
                thick = 1.0 / fld.c if math.isfinite(fld.z0) and fld.c > 0 else 1.0
                t.support_flat, t.support_reslice = True, bool(st.support_reslice)
                t.support_interleave = bool(st.support_interleave)
                if st.support_reslice:  # planned on the real part: Orca's layer value is the real height
                    t.support_z_of = lambda x, y, zg: np.broadcast_to(np.asarray(zg, dtype=float), np.shape(x)).copy()
                else:
                    t.support_z_of = lambda x, y, zg: np.broadcast_to(
                        np.asarray(fld.base_z(np.asarray(zg, dtype=float) - zs), dtype=float) + zs, np.shape(x)).copy()
                t.support_flow = lambda x, y, z: np.where(np.asarray(z, dtype=float) - zs > fld.z0, thick, 1.0) \
                    + 0.0 * np.asarray(x, dtype=float)
        if st.solid is not None:
            t.inside = st.solid.inside
        if st.support_need is not None:
            t.support_needed, t.support_touch = st.support_need.needed, st.support_need.touch
    bp = st.bottom_plan
    if bp is not None and not bp.empty:
        for L, geom in bp.clips.items():
            t.clip_by_z[round(st.layer_print_z[L], 3)] = geom
        for s in bp.shells:
            t.shells_after_z.setdefault(round(st.layer_print_z[s.insert_after_layer], 3), []).append(s)
        for ob in bp.obstacles:
            t.obstacles_after_z.setdefault(round(st.layer_print_z[ob.after_layer], 3), []).append((ob.footprint, ob.z_top))
    if st.wave is not None and st.wave_mode in ("top", "infill") and fld is None:
        t.wave_mode, t.wave = st.wave_mode, st.wave
    if st.bridge_params is not None and st.bridge_air:
        t.bridge_params, t.bridge_air = st.bridge_params, dict(st.bridge_air)
    if st.plan is not None and not st.plan.empty:
        for s in st.plan.shells:
            t.shells_after_z.setdefault(round(st.layer_print_z[s.insert_after_layer], 3), []).append(s)
    for v in t.shells_after_z.values():
        v.sort(key=lambda s: (s.component, -s.index))
    return t


# ------------------------------------------------------------- Orca layers
def _region_snapshot(layers) -> list | None:
    """Orca's own regions per layer as shapely geometry, or None when only one region is in use."""
    snap, used = [], set()
    for layer in layers:
        geoms = []
        for r in layer.regions():
            polys = [expolygon_to_shapely(s.expolygon) for s in r.slices.surfaces]
            g = shapely.union_all(polys) if polys else None
            geoms.append(None if g is None or g.is_empty else g)
        used.update(k for k, g in enumerate(geoms) if g is not None)
        snap.append(geoms)
    return snap if len(used) > 1 else None


def skin_under_shells(layers, cuts: dict, n: int, k: int, bottom: int = 3) -> int:
    """Re-type the infill surfaces of the layers cut back under curved shells (``cuts``: layer index ->
    area removed) so the ``n`` shells are the top of a ``k``-layer top skin. Where the first cut above a
    point is j layers up (the layers between all solid there): j <= keep (= max(k - n, 1)) stays solid (a
    top surface becomes solid infill; at j == keep, over the sparse infill, a bridge); keep < j <= 2k
    becomes sparse infill: Orca made it solid only for the cut (its top skin, deeper on slopes for the
    skin's thickness across the surface). Bottom surfaces and the ``bottom`` solid layers over them are
    never touched, nor the floor of a pocket (no material between it and the cut). Returns how many
    surfaces changed."""
    ST = orca.host.SurfaceType
    keep = max(int(k) - int(n), 1)
    if n <= 0 or not cuts:
        return 0
    reach = 2 * max(int(k), keep)
    geo: dict = {}

    def G(i):
        if i not in geo:
            geo[i] = _layer_geometry(layers[i]) if 0 <= i < len(layers) else Polygon()
        return geo[i]

    solid_types = (ST.stTop, ST.stInternalSolid, ST.stInternalBridge)
    changed = 0
    for L, layer in enumerate(layers):
        if not any((L + j) in cuts for j in range(1, reach + 1)):
            continue
        zones: dict[int, object] = {}
        cont = None  # where layers L+1 .. L+j-1 all have material
        for j in range(1, reach + 1):
            if L + j >= len(layers):
                break
            c = cuts.get(L + j)
            if c is not None and not c.is_empty:
                a = c if cont is None else c.intersection(cont)
                if not a.is_empty:
                    zones[j] = a
            cont = G(L + j) if cont is None else cont.intersection(G(L + j))
            if cont.is_empty:
                break
        if not zones:
            continue
        here = G(L)
        floor = shapely.union_all([here.difference(G(L - i)) for i in range(1, bottom + 1)])  # bottom skin
        solid = shapely.union_all([a for j, a in zones.items() if j <= keep]).difference(floor)
        sparse = shapely.union_all([a for j, a in zones.items() if j > keep]).difference(floor)
        bridge = zones[keep].difference(floor) if keep in zones and any(j > keep for j in zones) else None
        for region in layer.regions():
            fs = region.fill_surfaces
            surfs = list(fs.surfaces)
            if not surfs:
                continue
            plan, touched = [], False
            for s in surfs:
                t = s.surface_type
                geom = expolygon_to_shapely(s.expolygon)
                pieces = []
                if t in solid_types:
                    for zone, new_t in ((sparse, ST.stInternal), (bridge, ST.stInternalBridge),
                                        (solid, ST.stInternalSolid)):
                        if zone is None or zone.is_empty or geom.is_empty or new_t == t:
                            continue
                        if new_t == ST.stInternalSolid and t != ST.stTop:
                            continue  # solid and bridge stay as Orca made them
                        part = geom.intersection(zone)
                        if part.area > 1e-4:
                            pieces.append((new_t, part))
                            geom = geom.difference(zone)
                if pieces:
                    touched = True
                    changed += 1
                    pieces.append((t, geom))
                else:
                    pieces = [(t, None)]
                plan.append((s, pieces))
            if not touched:
                continue
            # fresh copies only: the collection's own refs die when it is replaced
            fs.set([_copy_surface(s, t, ex, _SKIN_ATTRS) for s, pieces in plan for t, g in pieces
                    for ex in shapely_to_expolygons(expolygon_to_shapely(s.expolygon) if g is None else g)])
    return changed


def _top_slope(mesh, grid) -> np.ndarray:
    """Slope of a mesh's top on a grid, degrees, averaged over about 0.4 mm (as the curved tops planner)."""
    from .geometry.raster import gaussian_smooth, rasterize

    H, Nz = rasterize(mesh, grid, "top")
    raw = np.degrees(np.arccos(np.clip(Nz, 0.0, 1.0)))
    return gaussian_smooth(raw, 0.4 / grid.res, np.isfinite(H))


def _apply_cuts(layers, cuts: dict) -> None:
    """Take each layer's cut (layer index -> area) out of its regions."""
    for L, cut in cuts.items():
        if L < len(layers) and not cut.is_empty:
            for region in layers[L].regions():
                _subtract_from_region(region, cut)
            layers[L].make_slices()


def _subtract_from_region(region, cut) -> None:
    surfaces = region.slices.surfaces
    if not surfaces:
        return
    by_type: dict = {}
    changed = False
    for s in surfaces:
        poly = expolygon_to_shapely(s.expolygon)
        if not poly.intersects(cut):  # a copy: the collection's own refs die when it is replaced below
            by_type.setdefault(s.surface_type, []).extend(shapely_to_expolygons(poly))
            continue
        changed = True
        by_type.setdefault(s.surface_type, []).extend(shapely_to_expolygons(poly.difference(cut)))
    if not changed:
        return
    items = [(t, ex) for t, ex in by_type.items() if ex]
    if not items:
        region.slices.clear()
        return
    region.slices.set(items[0][1], items[0][0])
    for t, ex in items[1:]:
        region.slices.append(ex, t)


def _layer_geometry(layer):
    polys = [expolygon_to_shapely(e) for e in layer.lslices()]
    return shapely.union_all(polys) if polys else Polygon()


def _bridge_air(layers) -> dict:
    """Air under every layer that has bridge infill (object frame)."""
    out, below = {}, None
    for i, layer in enumerate(layers):
        cur = None
        if i > 0 and any(p.role == "Bridge" for r in layer.regions() for p in r.fills.flatten_paths()):
            cur = _layer_geometry(layer)
            if below is None:
                below = _layer_geometry(layers[i - 1])
            air = cur.difference(below)
            if not air.is_empty:
                out[round(float(layer.print_z), 3)] = air
        below = cur
    return out


def _first_layer_bbox(layer):
    lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for region in layer.regions():
        for coll in (region.perimeters, region.fills):
            for path in coll.flatten_paths():
                pts = np.asarray(path.points(), dtype=float)
                if len(pts):
                    lo, hi = np.minimum(lo, pts[:, :2].min(axis=0)), np.maximum(hi, pts[:, :2].max(axis=0))
    if not np.isfinite(lo).all():
        return None
    sc = _scale()
    return (float(lo[0] * sc), float(lo[1] * sc), float(hi[0] * sc), float(hi[1] * sc))


def _model_id(mo) -> str | None:
    try:
        return str(mo.id())
    except Exception:
        return None


def _plate_models(ctx) -> tuple[frozenset, frozenset] | None:
    """(model object ids, print object ids) of the plate being sliced; None when unknown."""
    try:
        objs = list(ctx.print.objects())
        return frozenset(str(o.model_object().id()) for o in objs), frozenset(str(o.id()) for o in objs)
    except Exception:
        return None


def _forget_earlier(mo, key: str, plate: tuple | None = None) -> None:
    """Drop what an earlier slice of this plate left for this object (Orca
    rebuilds a PrintObject with a new id when the plate changes). Kept: other
    objects of this print with the same name, and states of other plates."""
    mid = _model_id(mo)
    for k, s in list(REGISTRY.items()):
        if k == key or not (s.name == mo.name or (mid is not None and s.model_id == mid)):
            continue
        if plate is not None and k.rsplit("#", 1)[-1] in plate[1]:
            continue
        if plate is None or s.plate_models is None or s.plate_models == plate[0]:
            del REGISTRY[k]


def _world_xy(mo, shift) -> list:
    """Where the slicing frame's origin is on the plate, per model instance."""
    out = []
    try:
        for inst in mo.instances():
            m = np.asarray(inst.matrix(), dtype=float)
            if m.shape == (4, 4):
                out.append((float(m[0, 3] - shift[0]), float(m[1, 3] - shift[1])))
    except Exception:
        pass
    return out


def _support_checks(st: ObjectState, get, force: bool = False) -> None:
    """Build (or drop) the checks that leave out bad support for a field-mode
    object: inside the part, and holding nothing up with the real layers."""
    if st.layer_field is None or st.mesh is None:
        return
    on = force or _on(get, "enable_support")
    stype = str(get("support_type") or "").lower()
    key = (on, stype, _num(get, "support_threshold_angle", 30.0), str(get("support_line_width") or ""))
    if key == st.support_key and (st.solid is not None or not on):
        return
    st.support_key = key
    st.warnings = [w for w in st.warnings if not w.startswith(("supports: left out", "support check skipped"))]
    if not on:
        st.solid = st.support_need = None
        return
    from .geometry.mesh import SolidColumns
    from .support import SupportNeed, auto_threshold

    if st.solid is None:
        st.solid = SolidColumns(st.mesh, res=0.5)
    note = "supports: left out where they'd be inside the part, under the bed or in a cut plane's gap"
    st.support_need = None
    if "manual" not in stype:
        # automatic supports: Orca decided in layer space what needs support; keep only what holds
        # up a surface that needs it with the real layers (a manual type keeps every enforcer)
        try:
            nozzle = _num(get, "nozzle_diameter", 0.4)
            thr = _num(get, "support_threshold_angle", 30.0)
            if thr <= 0:
                lw = _num(get, "support_line_width", 0.0, nozzle) or _num(get, "line_width", 0.0, nozzle) or 1.05 * nozzle
                thr = auto_threshold(_num(get, "layer_height", 0.2), lw)
            st.support_need = SupportNeed(st.mesh, st.layer_field, threshold_deg=thr, res=0.5)
            note += ", or hold nothing up with the tilted layers"
        except Exception as exc:  # keep Orca's supports rather than fail
            st.warnings.append(f"support check skipped: {exc}")
    st.warnings.append(note)


def _step_label(step, ctx) -> str:
    try:
        obj = ctx.object
        name = obj.model_object().name if obj is not None else ""
    except Exception:
        name = ""
    label = getattr(step, "name", str(step))
    return f"{label} {name!r}" if name else label


_SKIN_ATTRS = ("bridge_angle", "thickness", "thickness_layers", "extra_perimeters")


def _copy_surface(sf, surface_type=None, expolygon=None, attrs=("thickness", "bridge_angle", "extra_perimeters")):
    """A copy of a live Surface (references die when the collection is set again), optionally of
    another type or shape."""
    out = orca.host.Surface(sf.surface_type if surface_type is None else surface_type,
                            sf.expolygon if expolygon is None else expolygon)
    for attr in attrs:
        try:
            setattr(out, attr, getattr(sf, attr))
        except Exception:
            pass
    return out


def _state_for(print_object) -> ObjectState | None:
    return REGISTRY.get(f"{print_object.model_object().name}#{print_object.id()}")

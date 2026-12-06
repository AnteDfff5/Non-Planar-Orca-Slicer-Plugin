"""The Cut planes tool: Unlayered-style cut planes in stock OrcaSlicer.

A Script capability. Run it from Orca's Speed Dial (press Space in the 3D
view, or File > Open Speed Dial, and type "Cut planes"; pin it to get a
one-key shortcut) or with Run in the Plugins dialog. It opens a panel beside
the 3D view that shows the chosen object, coloured by the segments its cut
planes make, with stripes along each segment's layers. Planes are placed and
tilted there, each separate part above a plane gets its own build direction,
and Save stores them for the slicing step (by object name).

The model is read through ``orca.host.model()`` (read-only). Saved planes go
into the process preset (``cut_planes`` in the plugin's settings there), so
Orca slices again and keeps them with the project. Planes an older version
kept in this capability's own config are still read.
"""

from __future__ import annotations

import json
import math

import numpy as np

import orca

from . import config as cfgmod
from . import cutplanes
from .cutplanes import decimate, plan_planes, tilt_dir_of
from .geometry.mesh import Mesh
from .planes import Segment, SegmentField
from .notify import page_message, without_bytecode


def _mat(m) -> np.ndarray:
    a = np.asarray(m, dtype=np.float64)
    return a if a.shape == (4, 4) else np.eye(4)


def tool_mesh(mo) -> tuple[Mesh, list, tuple]:
    """Model parts of a ModelObject in the tool frame: rotated and scaled as
    on the plate, XY centred on its bounding box, bottom at z = 0 (the same
    frame the slicing step uses, up to a shift).

    Also returns ``(linear, origin)``: the instance's rotation/scale and where
    the object's own origin lands in this frame (saved with the planes so they
    can follow the object when it is turned on the plate)."""
    try:
        inst = _mat(mo.instances()[0].matrix())
    except Exception:
        inst = np.eye(4)
    inst = inst.copy()
    inst[:3, 3] = 0.0
    parts, named = [], []
    for vol in mo.volumes():
        tm = vol.mesh()
        v = np.asarray(tm.vertices(), dtype=np.float64).reshape(-1, 3)
        f = np.asarray(tm.triangles(), dtype=np.int64).reshape(-1, 3)
        m = Mesh(v, f).transformed(inst @ _mat(vol.matrix()))
        try:
            is_part = bool(vol.is_model_part())
        except Exception:
            is_part = True
        if is_part:
            parts.append(m)
        named.append((vol.name, m))
    if not parts:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)), [], (inst[:3, :3], np.zeros(3))
    mesh = Mesh.concat(parts)
    lo, hi = mesh.bounds
    shift = (-0.5 * (lo[0] + hi[0]), -0.5 * (lo[1] + hi[1]), -lo[2])
    return (mesh.translated(*shift), [(n, m.translated(*shift)) for n, m in named],
            (inst[:3, :3], np.asarray(shift, dtype=float)))


def _frame_key(mo) -> tuple:
    """Changes when the object is moved, turned, scaled or edited."""
    mats = []
    try:
        mats.append(_mat(mo.instances()[0].matrix()))
    except Exception:
        pass
    for vol in mo.volumes():
        try:
            mats.append(_mat(vol.matrix()))
        except Exception:
            pass
    return tuple(np.round(np.concatenate([m.ravel() for m in mats]), 4).tolist()) if mats else ()


def _round(a, nd=2) -> list:
    return np.round(np.asarray(a, dtype=float), nd).ravel().tolist()


def _clean_build(b):
    if b in ("plane", "vertical", "lean"):
        return b
    if isinstance(b, dict):
        return {"tilt": float(np.clip(float(b.get("tilt", 0.0)), 0.0, 85.0)), "dir": float(b.get("dir", 0.0)) % 360.0}
    return "plane"


def clean_planes(planes) -> list[dict]:
    """Planes from the page, checked and limited to what the slicer reads."""
    out = []
    for p in planes or []:
        if not isinstance(p, dict):
            continue
        try:
            q = {"x": float(p.get("x", 0.0)), "y": float(p.get("y", 0.0)), "z": float(p.get("z", 0.0)),
                 "split": bool(p.get("split", True))}
            if p.get("ax") is not None or p.get("ay") is not None:  # the two turns the panel sets: they are the plane
                q["ax"] = float(np.clip(float(p.get("ax") or 0.0), -80.0, 80.0))
                q["ay"] = float(np.clip(float(p.get("ay") or 0.0), -80.0, 80.0))
                t, d = tilt_dir_of(cutplanes.normal_from_angles(q["ax"], q["ay"]))
            else:
                t, d = float(p.get("tilt", 0.0)), float(p.get("dir", 0.0))
            q["tilt"], q["dir"] = round(float(np.clip(t, 0.0, 85.0)), 4), round(d % 360.0, 4)
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in q.values() if isinstance(v, float)):
            continue
        if not q["split"]:
            q["build"] = _clean_build(p.get("build", "plane"))
        if p.get("enabled", True) is False:
            q["enabled"] = False  # kept, but left out of the preview and of slicing
        parts = []
        for e in p.get("parts") or []:
            try:
                at = [float(t) for t in e.get("at")]
            except (TypeError, ValueError, AttributeError):
                continue
            if len(at) == 3:
                parts.append({"at": at, "build": _clean_build(e.get("build", "plane"))})
        q["parts"] = parts
        out.append(q)
    return out


def _gone() -> dict:
    return {"type": "error", "message": "That object is no longer on the plate. Press reload."}

class ToolSession:
    """The panel's logic: messages from the page in, replies out (no UI here)."""

    def __init__(self, model_fn, load_store, save_store, settings_fn=None):
        self.model_fn = model_fn
        self.load_store = load_store
        self.save_store = save_store
        self.settings_fn = settings_fn or (lambda: cfgmod.load(None))
        self.cache: dict = {}

    # ------------------------------------------------------------ helpers
    def _objects(self):
        try:
            return list(self.model_fn().objects())
        except Exception:
            return []

    def _entry(self, oid):
        for mo in self._objects():
            if str(mo.id()) == str(oid):
                key = (str(oid), mo.name, len(mo.volumes()), _frame_key(mo))
                hit = self.cache.get(str(oid))
                if hit is not None and hit["key"] == key:
                    return hit
                mesh, named, frame = tool_mesh(mo)
                disp = _display_mesh(mesh)
                cent = disp.vertices[disp.faces].mean(axis=1) if len(disp.faces) else np.zeros((0, 3))
                mods = []
                for name, m in named:
                    d = cfgmod.parse_directive(name)
                    if d is not None and d.kind == "cut" and len(m.vertices) >= 4:
                        mods.append((name, _modifier_cut(name, m)))
                hit = {"key": key, "mo": mo, "mesh": mesh, "disp": disp, "cent": cent, "mods": mods, "frame": frame}
                self.cache[str(oid)] = hit
                return hit
        return None

    def _settings(self):
        try:
            return self.settings_fn()
        except Exception:
            return cfgmod.load(None)

    # ------------------------------------------------------------ messages
    def handle(self, msg) -> list[dict]:
        if not isinstance(msg, dict):
            return []
        cmd = msg.get("cmd")
        try:
            if cmd == "hello":
                return [self._hello()]
            if cmd == "load":
                return [self._load(msg.get("object"))]
            if cmd == "preview":
                return [self._preview(msg.get("object"), clean_planes(msg.get("planes")), msg.get("seq"))]
            if cmd == "auto":
                return [self._auto(msg.get("object"))]
            if cmd == "save":
                return [self._save(msg.get("object"), clean_planes(msg.get("planes")))]
        except Exception as exc:  # never take Orca down from a panel message
            return [{"type": "error", "message": f"{type(exc).__name__}: {exc}"}]
        return []

    def _hello(self) -> dict:
        saved = self._all_saved()
        objs = []
        for mo in self._objects():
            try:
                mesh, named, _ = tool_mesh(mo)
                lo, hi = mesh.bounds if len(mesh.vertices) else (np.zeros(3), np.zeros(3))
            except Exception:
                continue
            mods = sum(1 for n, _ in named if (cfgmod.parse_directive(n) or cfgmod.Directive("")).kind == "cut")
            planes = (saved.get(mo.name) or {}).get("planes") or []
            objs.append({"id": str(mo.id()), "name": mo.name, "size": _round(hi - lo, 1), "planes": len(planes), "modifier_cuts": mods})
        cfg = self._settings()
        return {"type": "objects", "objects": objs,
                "limits": {"max_tilt": float(cfg.get("max_tilt") or 0.0), "segment_tilt": float(cfg["segments"].get("max_tilt", 40.0)),
                           "max_thickness_ratio": float(cfg["segments"].get("max_thickness_ratio", 1.6)),
                           "head_slopes": _head_slopes(cfg)}}

    def _load(self, oid) -> dict:
        e = self._entry(oid)
        if e is None:
            return _gone()
        lo, hi = e["mesh"].bounds
        saved = self._all_saved().get(e["mo"].name) or {}
        size = hi - lo
        planes, problem = cutplanes.reframe(saved, *e["frame"], e["mesh"].vertices)
        stale = bool(saved.get("planes")) and problem is not None
        if stale:
            planes = saved.get("planes") or []  # shown as they were saved, for the user to fix
        mods = []
        for name, seg in e["mods"]:
            t, d = tilt_dir_of(seg.normal)
            mods.append({"name": name, "x": round(seg.origin[0], 2), "y": round(seg.origin[1], 2), "z": round(seg.origin[2], 2),
                         "tilt": round(t, 1), "dir": round(d, 1)})
        return {"type": "mesh", "object": str(oid), "name": e["mo"].name, "size": _round(size, 2),
                "vertices": _round(e["disp"].vertices, 2), "faces": e["disp"].faces.ravel().astype(int).tolist(),
                "planes": planes, "stale": stale, "stale_reason": problem if stale else None, "modifier_cuts": mods}

    def _preview(self, oid, planes, seq=None) -> dict:
        e = self._entry(oid)
        if e is None:
            return _gone()
        cfg = self._settings()
        mesh = e["mesh"]
        cap = float(cfg["segments"].get("max_tilt", 40.0))
        gmt = float(cfg.get("max_tilt") or 0.0)
        limit = min(cap, gmt) if gmt > 0 else cap  # for "follow its lean" builds only: planes you place are yours
        plans, warnings = plan_planes(mesh, planes, max_tilt=limit, name="Plane")
        slopes = _head_slopes(cfg)
        mod_segs = [seg for _, seg in e["mods"]]
        segs = mod_segs + [s for p in plans for s in p.segments]
        top = float(mesh.bounds[1][2]) if len(mesh.vertices) else 0.0
        cent = e["cent"]
        owners = np.full(len(cent), -1, dtype=np.int64)
        phi = cent[:, 2].copy() if len(cent) else np.zeros(0)
        fld = None
        if segs:
            fld = _fit(segs, mesh, top, HARD_THICKNESS_RATIO, warnings, float(cfg["segments"].get("max_thickness_ratio", 1.6)))
            if len(cent):
                owners = fld.membership(cent[:, 0], cent[:, 1], cent[:, 2])
                phi = fld.phi(cent[:, 0], cent[:, 1], cent[:, 2])
        # segment index -> colour slot: modifier cuts first, then planes' parts in order
        colour = {}
        slot = 1
        for k in range(len(mod_segs)):
            colour[k] = slot
            slot += 1
        info = []
        k = len(mod_segs)
        for p in plans:
            if p.disabled:
                info.append({"parts": [], "off": True})
                continue
            parts = []
            for j, seg in enumerate(p.segments):
                colour[k] = slot
                part = p.parts[j] if j < len(p.parts) else None
                t, d = tilt_dir_of(seg.layer_normal)
                entry = {"slot": slot, "tilt": round(t, 1), "dir": round(d, 1), "build": p.builds[j] if j < len(p.builds) else "plane",
                         "at": _round(part.centroid, 2) if part is not None else None,
                         "lean": [round(part.lean[0], 1), round(part.lean[1], 1)] if part is not None else None}
                clears = _clears(slopes, d + 180.0)  # previous layers rise on the side the plane leans away from
                if clears is not None and t > clears + 0.5:
                    warnings.append(f"{seg.name}: layers lean {t:.0f}°; your head clears about {clears:.0f}° that way. "
                                    "It slices; check the head warnings after slicing")
                elif gmt > 0 and t > gmt + 0.5:
                    warnings.append(f"{seg.name}: layers lean {t:.0f}°, more than your warning angle of {gmt:.0f}°")
                parts.append(entry)
                slot += 1
                k += 1
            if not p.segments:
                warnings.append(f"Plane {p.index + 1} doesn't cut the object")
            info.append({"parts": parts})
        slots = np.array([colour.get(int(o), 0) for o in owners], dtype=int) if len(owners) else np.zeros(0, dtype=int)
        arrows = []
        if fld is not None:
            v = mesh.vertices
            own = fld.membership(v[:, 0], v[:, 1], v[:, 2])
            for k2, seg in enumerate(fld.segments):
                m = own == k2
                if m.any():
                    c = v[m].mean(axis=0)
                    arrows.append({"slot": colour.get(k2, 0), "at": _round(c, 2), "dir": _round(seg.layer_normal, 4)})
        return {"type": "preview", "seq": seq, "slots": slots.tolist(), "phi": _round(phi, 2), "planes": info,
                "modifiers": len(mod_segs), "arrows": arrows, "warnings": warnings, "compression": round(1.0 / fld.c, 2) if fld is not None and fld.c < 1 else 1.0}

    def _auto(self, oid) -> dict:
        e = self._entry(oid)
        if e is None:
            return _gone()
        from .skeleton import auto_cuts

        cfg = self._settings()
        seg_cfg = cfg["segments"]
        gmt = float(cfg.get("max_tilt") or 0.0)
        cap = float(seg_cfg.get("max_tilt", 40.0))
        cuts = auto_cuts(e["mesh"], max_tilt=min(cap, gmt) if gmt > 0 else cap, min_lean=float(seg_cfg.get("min_lean", 10.0)))
        planes = []
        for c in cuts:
            t, d = tilt_dir_of(c.normal)
            planes.append({"x": round(c.origin[0], 2), "y": round(c.origin[1], 2), "z": round(c.origin[2], 2),
                           "tilt": round(t, 1), "dir": round(d, 1), "split": True, "parts": []})
        return {"type": "auto", "object": str(oid), "planes": planes,
                "message": f"Found {len(planes)} leaning branch(es)." if planes else "No leaning branches found."}

    def _save(self, oid, planes) -> dict:
        e = self._entry(oid)
        if e is None:
            return _gone()
        lo, hi = e["mesh"].bounds
        name = e["mo"].name
        entry = {"size": _round(hi - lo, 2), "planes": planes, "frame": cutplanes.frame_of(*e["frame"])} if planes else None
        # the process preset is the store (written next, on a worker thread); an older version's copy
        # in the tool's own config would win over a removal, so it goes
        if name in self.load_store():
            self.save_store({k: v for k, v in self.load_store().items() if k != name})
        return {"type": "saved", "object": str(oid), "ok": True, "count": len(planes), "name": name, "entry": entry}

    def _all_saved(self) -> dict:
        """Saved planes per object name: the effective main settings' (the
        process preset's) over the tool's own store."""
        try:
            primary = self._settings().get("cut_planes")
        except Exception:
            primary = None
        out = dict(self.load_store())
        if isinstance(primary, dict):
            out.update(primary)
        return out


def _display_mesh(mesh: Mesh, max_faces: int = 24000) -> Mesh:
    """The mesh for the panel's 3D view: fine enough for layer stripes on
    boxy models, coarse enough to draw quickly."""
    if not len(mesh.faces):
        return mesh
    lo, hi = mesh.bounds
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    fine = mesh.subdivided(diag / 90.0) if len(mesh.faces) < max_faces // 4 else mesh
    if len(fine.faces) > 4 * max_faces:  # subdividing a mid-size mesh went too far
        fine = mesh
    return decimate(fine, max_faces)


def _modifier_cut(name: str, m: Mesh) -> Segment:
    from .adapter import cut_from_modifier

    return cut_from_modifier(name, m)


HARD_THICKNESS_RATIO = 4.0  # as in the slicer: past the configured ratio it warns, past this it refuses


def _head_slopes(cfg) -> dict | None:
    """Steepest slope the measured head follows, per side (deg), or None."""
    from .head import head_from_clearance

    try:
        head = head_from_clearance(cfg.get("clearance"))
    except Exception:
        return None
    if head is None:
        return None
    return {k: round(head.max_slope_deg(a, gap=0.2, reach=30.0), 1)
            for k, a in (("xpos", 0.0), ("ypos", 90.0), ("xneg", 180.0), ("yneg", 270.0))}


def _clears(slopes: dict | None, azimuth: float) -> float | None:
    """Head slope towards ``azimuth`` (deg), blended between the two nearest sides."""
    if not slopes:
        return None
    a = math.radians(azimuth)
    c, s = math.cos(a), math.sin(a)
    sx = slopes["xpos"] if c >= 0 else slopes["xneg"]
    sy = slopes["ypos"] if s >= 0 else slopes["yneg"]
    return c * c * sx + s * s * sy


def _fit(segs, mesh, top, ratio, warnings, prefer=None) -> SegmentField:
    """Nest and fit the segments; on a fit error keep a preview and say why."""
    from .planes import build_segment_field

    try:
        return build_segment_field(segs, mesh, top=top, max_thickness_ratio=ratio, prefer_ratio=prefer)
    except ValueError as exc:
        warnings.append(str(exc))
        for s in segs:
            s.parent = -1
        return build_segment_field(segs, mesh, top=top, max_thickness_ratio=1e9)


class CutPlanesTool(orca.script.ScriptPluginCapabilityBase):
    """Script capability: opens the Cut planes panel."""

    def __init__(self):
        super().__init__()
        self._panel = None
        self.store_thread = None
        self._session = ToolSession(orca.host.model, self._load_store, self._save_store, self._main_settings)
        cutplanes.register_tool(self)

    def get_name(self):
        return "Cut planes"

    def get_default_config(self):
        return {"objects": {}}

    def _load_store(self) -> dict:
        try:
            data = json.loads(self.get_config() or "{}")
        except Exception:
            data = {}
        objs = data.get("objects") if isinstance(data, dict) else None
        return dict(objs) if isinstance(objs, dict) else {}

    def _save_store(self, objects: dict) -> bool:
        return bool(self.save_config(json.dumps({"objects": objects})))

    def _main_settings(self) -> dict:
        from .settings_panel import main_settings

        return main_settings()

    @without_bytecode
    def execute(self):
        from .assets import read

        try:
            if self._panel is not None and self._panel.is_open():
                self._panel.show()
                return orca.ExecutionResult.success()
        except Exception:
            self._panel = None
        ui = orca.host.ui
        self._session.cache.clear()
        self._panel = ui.create_dock_panel(read("ui/cutplanes.html"), title="Cut planes", width=400, height=760,
                                           on_message=self._on_message, on_close=self._on_close, dock="right")
        return orca.ExecutionResult.success()

    @without_bytecode
    def _on_message(self, data):
        self.handle(data, self._post_panel)

    def _post_panel(self, msg):
        if self._panel is not None:
            self._panel.post(msg)

    def handle(self, data, post):
        """A message from a Cut planes page: this tool's own panel, or the Cut planes
        tab of the settings panel (``post`` sends the replies back to that page)."""
        data = page_message(data)
        if data is None:
            return
        from . import presetstore

        if data.get("cmd") == "hello":
            self._session.cache.clear()  # a page (re)opened: read the plate afresh
        if data.get("cmd") == "select":
            def done_select(ok, msg):
                post({"type": "pipeline", "selected": bool(presetstore.is_selected()), "ok": ok, "message": msg})

            self.store_thread = presetstore.write_async(presetstore.select, done_select)
            return
        for reply in self._session.handle(data):
            entry = reply.pop("entry", None) if reply.get("type") == "saved" else None
            post(reply)
            if reply.get("type") == "saved" and reply.get("ok"):
                self.store_thread = self._store_in_preset(reply["name"], entry, reply.get("object"), post)
        if data.get("cmd") == "hello":  # does Orca run the plugin when it slices? (not in a new project)
            post({"type": "pipeline", "selected": presetstore.is_selected()})

    def _store_in_preset(self, name: str, entry, oid, post=None):
        """Write the planes into the process preset (worker thread): Orca then
        knows the slice is out of date, and they are saved with the project."""
        from . import presetstore

        switched = []

        def change(cap):
            planes = dict(cap.get("cut_planes") or {})
            if entry:
                planes[name] = entry
            else:
                planes.pop(name, None)
            cap["cut_planes"] = planes
            in_use = entry and any(p.get("enabled", True) is not False for p in entry.get("planes") or [])
            if in_use and cfgmod.load(cap)["mode"] == "off":  # Off uses no planes: saving planes means "use them"
                cap["mode"] = "tilted"
                switched.append(True)
            return cap

        def done(ok, msg):
            mode_note = " The mode was Off: it is now Tilted layers, so the planes are used." if ok and switched else ""
            (post or self._post_panel)({"type": "stored", "object": oid, "ok": ok, "message": msg, "mode": "tilted" if switched else None,
                                         "selected": presetstore.is_selected()})
            if ok:
                try:  # an open settings page shows what is stored now (its own copy would be stale)
                    from .settings_panel import refresh_open_panels

                    refresh_open_panels()
                except Exception:
                    pass
            try:
                ui = orca.host.ui
                if ok:
                    ui.push_notification(ui.NotificationLevel.RegularNotificationLevel,
                                         f"Cut planes for {name} are in the process preset.{mode_note} Press Slice plate.")
                else:
                    ui.push_notification(ui.NotificationLevel.WarningNotificationLevel,
                                         f"Cut planes for {name} saved, but not in the process preset ({msg}). "
                                         "Change any process setting and back to make Orca slice again.")
            except Exception:
                pass

        base = self._main_settings()
        return presetstore.write_async(lambda: presetstore.update(change, base), done)

    def _on_close(self, *args):
        self._panel = None

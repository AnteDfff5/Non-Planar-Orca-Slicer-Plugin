"""The settings page, docked beside the plate (Space > Non-planar settings).

Saved from the docked panel, the settings go into the process preset
(:mod:`.presetstore`), so Orca knows the slice is out of date and saves them
with the project. The same page is Orca's config dialog for the plugin
(Plugins > Config), which saves the plugin's defaults through
``window.orca.saveConfig``.
"""

from __future__ import annotations

import json

import orca

from . import config as cfgmod
from . import cutplanes, presetstore
from .assets import read
from .head import clearance_summary, head_from_clearance
from .notify import LAST_MESSAGES, page_message, without_bytecode


#: settings panels that are open (the Cut planes tool tells them when it saved)
OPEN: list = []


def main_settings() -> dict:
    """The settings the next slice uses: the process preset's own, else the slicing
    capability's (the plugin's defaults)."""
    from .adapter import INSTANCES

    entry = presetstore.our_entry()
    if entry and isinstance(entry.get("cap_config"), dict):
        try:
            return cfgmod.load(entry["cap_config"])
        except (ValueError, TypeError):
            pass
    for cap in reversed(INSTANCES):
        try:
            return cfgmod.load(cap.get_config())
        except Exception:
            continue
    entry = presetstore.our_entry()  # no slicing capability yet: the preset's own settings
    try:
        return cfgmod.load(entry["cap_config"] if entry and isinstance(entry.get("cap_config"), dict) else None)
    except (ValueError, TypeError):
        return cfgmod.load(None)


def head_summary(clearance) -> dict | None:
    head = head_from_clearance(clearance)
    return clearance_summary(head) if head is not None else None


def page(cfg: dict, preset: str = "", dialog: bool = False) -> str:
    """The page with its data: the settings, the defaults, saved planes per object, the head summary."""
    planes = {k: len((v or {}).get("planes") or []) for k, v in cutplanes.saved_objects(cfg.get("cut_planes")).items()
              if isinstance(v, dict)}
    boot = {"config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "defaults": cfgmod.DEFAULTS,
            "preset": preset, "dialog": dialog, "planes": planes, "head": head_summary(cfg.get("clearance")),
            "plate": [] if dialog else plate_objects(), "selected": True if dialog else presetstore.is_selected(),
            "build": _build_label(),
            "messages": list(LAST_MESSAGES)}
    # "</" in the data (an object name, say) would end the page's <script> early
    return read("ui/settings.html").replace("__BOOT__", json.dumps(boot).replace("</", "<\\/"))


def _build_label() -> str:
    from . import BUILD, __version__

    return f"{__version__} · build {BUILD}"


def page_for_dialog(cfg: dict) -> str:
    return page(cfg, dialog=True)


def merged_for_store(saved: dict, current: dict) -> dict:
    """A whole config from the page (Apply JSON), keeping what the page doesn't
    edit: the cut planes are the Cut planes tool's, always the stored ones."""
    out = cfgmod.load(saved) if isinstance(saved, dict) else cfgmod.load(None)
    out["cut_planes"] = (current or {}).get("cut_planes") or {}
    return out


def with_changes(current: dict, changes: dict) -> dict:
    """The stored settings with what the page changed (``{"a.b": value}``) on top:
    the page sends only its changes, so it never undoes what was stored since it
    opened (the Cut planes tool's planes and its Off -> Tilted switch)."""
    out = json.loads(json.dumps(current or {}))
    for path, value in (changes or {}).items():
        ks = [k for k in str(path).split(".") if k]
        if not ks or ks[0] == "cut_planes" or ks[0].startswith("_"):
            continue
        o = out
        for k in ks[:-1]:
            if not isinstance(o.get(k), dict):
                o[k] = {}
            o = o[k]
        o[ks[-1]] = value
    return cfgmod.load(out)


def with_object_changes(current: dict, objects: dict) -> dict:
    """The stored settings with what the page changed for single objects:
    ``{name: {"changes": {"a.b": value}, "reset": bool}}``. Reset drops the
    object's own settings; the print head and the limits stay global."""
    out = json.loads(json.dumps(current or {}))
    store = out.get("objects") if isinstance(out.get("objects"), dict) else {}
    out["objects"] = store
    for name, ch in (objects or {}).items():
        if not isinstance(ch, dict):
            continue
        name = str(name)
        if ch.get("reset"):
            store.pop(name, None)
        own = store.get(name) if isinstance(store.get(name), dict) else {}
        for path, value in (ch.get("changes") or {}).items():
            ks = [k for k in str(path).split(".") if k]
            if not ks or ks[0] in cfgmod.GLOBAL_ONLY or ks[0].startswith("_"):
                continue
            o = own
            for k in ks[:-1]:
                if not isinstance(o.get(k), dict):
                    o[k] = {}
                o = o[k]
            o[ks[-1]] = value
        if own:
            store[name] = own
        else:
            store.pop(name, None)
    return cfgmod.load(out)


def plate_objects() -> list[str]:
    """The names of the objects on the plate, each once (objects that share a name share their settings)."""
    try:
        names = [str(mo.name) for mo in orca.host.model().objects()]
    except Exception:
        return []
    return list(dict.fromkeys(names))


def slice_status() -> dict:
    try:
        from .adapter import slice_status as status

        return status()
    except Exception:
        return {"objects": [], "gcode": None}


def refresh_status() -> None:
    """Send what the last slice did to the open settings windows."""
    for sp in list(OPEN):
        sp._post({"type": "slice_status", "status": slice_status(), "selected": presetstore.is_selected()})


def refresh_open_panels() -> None:
    """Send the stored settings to the open settings panels (after the Cut planes tool saved)."""
    for sp in list(OPEN):
        sp.push_config()


def defaults_for_store(current: dict) -> dict:
    """The defaults, keeping the mode, the cut planes and the measured print head
    (the default mode is Off: restoring defaults shouldn't switch the plugin off)."""
    out = cfgmod.load(None)
    for k in ("mode", "cut_planes", "clearance", "max_tilt", "max_print_height"):
        if k in current:
            out[k] = current[k]
    return out


class SettingsPanel(orca.script.ScriptPluginCapabilityBase):
    """Script capability: the settings, docked beside the plate."""

    def __init__(self):
        super().__init__()
        self._panel = None
        self.store_thread = None

    def get_name(self):
        return "Non-planar settings"

    def get_default_config(self):
        return {}

    @without_bytecode
    def execute(self):
        try:
            if self._panel is not None and self._panel.is_open():
                self._panel.show()
                self.push_config()  # it may have been changed meanwhile (the Cut planes tool, another preset)
                return orca.ExecutionResult.success()
        except Exception:
            self._panel = None
        self._panel = orca.host.ui.create_dock_panel(page(main_settings(), presetstore.preset_name()),
                                                     title="Non-planar settings", width=470, height=820,
                                                     on_message=self._on_message, on_close=self._on_close, dock="right")
        if self not in OPEN:
            OPEN.append(self)
        return orca.ExecutionResult.success()

    def push_config(self):
        cfg = main_settings()
        self._post({"type": "config", "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                    "preset": presetstore.preset_name()})
        self._post({"type": "pipeline", "selected": presetstore.is_selected()})

    @without_bytecode
    def _on_message(self, data):
        data = page_message(data)
        if data is None:
            return
        cmd = data.get("cmd")
        if cmd == "hello":
            self._post({"type": "messages", "messages": list(LAST_MESSAGES)})
            self._post({"type": "plate_objects", "names": plate_objects()})
            self._post({"type": "pipeline", "selected": presetstore.is_selected()})
            self._post({"type": "slice_status", "status": slice_status()})
        elif cmd == "refresh":
            self.push_config()
            self._post({"type": "plate_objects", "names": plate_objects()})
            self._post({"type": "pipeline", "selected": presetstore.is_selected()})
            self._post({"type": "slice_status", "status": slice_status()})
        elif cmd == "select":
            def done_select(ok, msg):
                self._post({"type": "pipeline", "selected": bool(presetstore.is_selected()), "ok": ok, "message": msg})

            self.store_thread = presetstore.write_async(presetstore.select, done_select)
        elif cmd == "tool_page":  # the Cut planes tab: the tool's own page, run inside this panel
            self._post({"type": "tool_page", "html": read("ui/cutplanes.html")})
        elif cmd == "tool":
            tool = cutplanes._TOOL

            def to_tab(reply):
                self._post({"type": "tool", "msg": reply})

            if tool is None:
                to_tab({"type": "error", "message": "The Cut planes tool isn't loaded: run it once from Space > Cut planes."})
                return
            tool.handle(data.get("msg"), to_tab)
        elif cmd == "head":
            self._post({"type": "head", "summary": head_summary(data.get("clearance"))})
        elif cmd == "save" and any(isinstance(data.get(k), dict) for k in ("config", "changes", "objects")):
            whole, changes, objects = data.get("config"), data.get("changes"), data.get("objects")

            def apply(cur):
                out = merged_for_store(whole, cur) if isinstance(whole, dict) else with_changes(cur, changes or {})
                return with_object_changes(out, objects) if isinstance(objects, dict) else out

            try:  # refuse bad values before anything is written
                apply(main_settings())
            except (ValueError, TypeError) as exc:
                self._post({"type": "stored", "ok": False, "message": str(exc)})
                return
            result = {}

            def change(cur):
                result["config"] = apply(cur)
                return result["config"]

            def done(ok, msg):
                cfg = result.get("config")
                self._post({"type": "stored", "ok": ok, "message": msg, "selected": presetstore.is_selected(),
                            "config": {k: v for k, v in cfg.items() if not k.startswith("_")} if ok and cfg else None})

            self.store_thread = presetstore.write_async(lambda: presetstore.update(change, main_settings()), done)
        elif cmd == "defaults":
            kept = {}

            def reset(cur):
                kept["config"] = defaults_for_store(cur)
                return kept["config"]

            def done(ok, msg):
                self._done(ok, msg)
                if ok and "config" in kept:
                    self._post({"type": "config", "config": kept["config"]})

            self.store_thread = presetstore.write_async(lambda: presetstore.update(reset, main_settings()), done)

    def _post(self, data):
        if self._panel is not None:
            try:
                self._panel.post(data)
            except Exception:
                pass

    def _done(self, ok: bool, msg: str):
        self._post({"type": "stored", "ok": ok, "message": msg})

    def _on_close(self, *args):
        self._panel = None
        if self in OPEN:
            OPEN.remove(self)

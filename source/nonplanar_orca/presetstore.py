"""Plugin settings kept in the process preset.

OrcaSlicer stores per-preset plugin settings in the process setting
``print_plugin_config_overrides``: a JSON list with one entry per plugin
capability (``cap_config`` plus who it belongs to). The effective config a
capability reads while slicing is that entry when there is one.

Writing it goes through ``orca.host.preset.process.update()``, the same path
as editing any process setting in Orca's sidebar. Orca's docs list the preset
API as read-only; this call is not in them, but it works in Orca 2.6.0-dev. So, unlike the plugin's own
(global) config, a change here:

* marks the slice out of date, and *Slice plate* slices again;
* is saved with the preset, and with the project (3MF);
* shows the process preset as modified until the user saves it.

``update()`` must not be called from Orca's UI thread (it can wait for a
dialog), and panel messages arrive on the UI thread, so writes run on a
worker thread (:func:`write_async`).
"""

from __future__ import annotations

import json
import threading
from typing import Callable

KEY = "print_plugin_config_overrides"
#: the process setting that makes Orca call a slicing plugin (Process > Others > Slicing pipeline plugin);
#: empty in a new project, and then Orca never calls this plugin. Orca fills ``plugins`` in itself
PIPELINE_KEY = "slicing_pipeline_plugin"
CAPABILITY = "Non-planar"
CAPABILITY_TYPE = "slicing-pipeline"
DEFAULT_PLUGIN_KEY = "nonplanar_orca_plugin"


def _orca():
    import orca

    return orca


def _call(o):
    return o() if callable(o) else o


def _edited():
    """The process preset being edited (Orca's docs: ``edited_preset()``; 2.6.0-dev also has ``get_edited_preset()``)."""
    prints = _call(_call(_orca().host.preset_bundle).prints)
    fn = getattr(prints, "edited_preset", None) or getattr(prints, "get_edited_preset")
    return fn()


def preset_name() -> str:
    """Name of the process preset being edited ("" when unknown)."""
    try:
        return str(_call(_edited().name))
    except Exception:
        return ""


def decode(raw):
    """The JSON in a string option as Orca hands it back. Orca 2.5.1 returns the option
    serialized, with quotes and backslashes escaped (``[{\\"cap_config\\":...``), not
    plain JSON; read either (and a quoted form)."""
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    for _ in range(3):
        if not text:
            return None
        try:
            value = json.loads(text)
        except ValueError:
            try:
                value = json.loads('"' + text + '"')  # the escaped form: undo escape_string_cstyle
            except ValueError:
                return None
        if not isinstance(value, str):
            return value
        text = value.strip()
    return None


def read_overrides() -> list:
    """The current ``print_plugin_config_overrides`` list ([] when empty).

    It must be read right: everything that saves starts from it, and when it read as
    empty the settings page showed (and saved back) the slicing step's older copy, so
    saved settings seemed to vanish after a slice."""
    try:
        raw = _edited().config_value(KEY)
    except Exception:
        return []
    data = decode(raw)
    return [e for e in data if isinstance(e, dict)] if isinstance(data, list) else []


def is_selected() -> bool | None:
    """Whether Orca runs this plugin when it slices with the process preset being
    edited (None when that can't be read)."""
    try:
        raw = _edited().config_value(PIPELINE_KEY)
    except Exception:
        return None
    if isinstance(raw, (list, tuple)):
        raw = raw[0] if raw else ""
    if raw is None:
        return False
    return str(raw).replace('\\"', '"').strip().strip('"').strip() == CAPABILITY  # plain, quoted or escaped


def select() -> tuple[bool, str]:
    """Make Orca run this plugin when it slices (blocks: worker thread only)."""
    if is_selected():
        return True, ""
    try:
        _orca().host.preset.process.update(PIPELINE_KEY, CAPABILITY)
    except Exception as exc:
        return False, f"Non-planar couldn't be selected for slicing ({type(exc).__name__}: {exc}): select it under Process > Others > Slicing pipeline plugin (Advanced mode)"
    return True, "Non-planar is now selected for slicing (Process > Others > Slicing pipeline plugin)"


def _ours(entry: dict) -> bool:
    return entry.get("capability") == CAPABILITY and entry.get("capability_type", CAPABILITY_TYPE) == CAPABILITY_TYPE


def our_entry(overrides: list | None = None) -> dict | None:
    for e in read_overrides() if overrides is None else overrides:
        if _ours(e):
            return e
    return None


def plugin_key() -> str:
    """The key Orca knows this plugin by: from its own record (``plugins``, filled in when
    the plugin is selected, e.g. ``"nonplanar_orca_plugin;;Non-planar"``), else the installed
    file's name. It follows the file name, so a download saved as
    ``nonplanar_orca_plugin (1).py`` has another key, and settings filed under the default
    one never reached the slice."""
    try:
        raw = _edited().config_value("plugins")
        text = str((raw[0] if raw else "") if isinstance(raw, (list, tuple)) else (raw or "")).replace('\\"', '"')
        for part in text.replace("\n", ",").split(","):
            bits = [b.strip().strip('"').strip() for b in part.split(";")]
            if len(bits) >= 2 and bits[-1] == CAPABILITY and bits[0]:
                return bits[0]
    except Exception:
        pass
    try:
        from . import PLUGIN_KEY

        if PLUGIN_KEY:
            return PLUGIN_KEY
    except Exception:
        pass
    return DEFAULT_PLUGIN_KEY


def with_cap_config(overrides: list, cap_config: dict | None, version: str, key: str | None = None) -> list:
    """``overrides`` with our entry replaced by ``cap_config`` (None removes it);
    other plugins' entries are kept as they are."""
    out, done = [], False
    for e in overrides:
        if _ours(e):
            if cap_config is not None and not done:
                out.append(dict(e, cap_config=cap_config, plugin_version=e.get("plugin_version") or version,
                                plugin_key=key or e.get("plugin_key") or DEFAULT_PLUGIN_KEY))
                done = True
            continue
        out.append(e)
    if cap_config is not None and not done:
        key = key or DEFAULT_PLUGIN_KEY
        out.append({"cap_config": cap_config, "capability": CAPABILITY, "capability_type": CAPABILITY_TYPE,
                    "plugin_key": key, "plugin_version": version})
    return out


def write(cap_config: dict | None) -> tuple[bool, str]:
    """Store ``cap_config`` as this preset's Non-planar settings (None: remove
    them). Blocks; never call it from the UI thread."""
    from . import __version__

    try:
        raw = _edited().config_value(KEY)
    except Exception:
        raw = ""
    text = (raw[0] if raw else "") if isinstance(raw, (list, tuple)) else raw
    if isinstance(text, str) and text.strip() and not isinstance(decode(text), list):
        # never save over what can't be read: it may hold settings (and other plugins')
        return False, "the plugin settings in the process preset couldn't be read, so they were not overwritten"
    ok_sel, note = select() if cap_config is not None else (True, "")  # saved settings mean "use them"
    try:
        new = with_cap_config(read_overrides(), cap_config, __version__, plugin_key())
        _orca().host.preset.process.update(KEY, json.dumps(new, separators=(",", ":")) if new else "")
    except Exception as exc:  # report, don't raise into Orca
        return False, f"{type(exc).__name__}: {exc}"
    name = preset_name()
    msg = f"Stored in the process preset “{name}”" if name else "Stored in the process preset"
    if note:
        msg += "; " + note[0].lower() + note[1:] if ok_sel else ". " + note
    return True, msg


def update(fn: Callable[[dict], dict | None], base: dict) -> tuple[bool, str]:
    """Read our settings (the preset's, or ``base`` when the preset has none),
    let ``fn`` change them, store the result. Blocks (worker thread only)."""
    entry = our_entry()
    cur = entry.get("cap_config") if entry and isinstance(entry.get("cap_config"), dict) else base
    return write(fn(json.loads(json.dumps(cur))))


def write_async(job: Callable[[], tuple[bool, str]], done: Callable[[bool, str], None] | None = None) -> threading.Thread:
    """Run a preset write on a worker thread; ``done(ok, message)`` afterwards."""

    def run():
        try:
            ok, msg = job()
        except Exception as exc:
            ok, msg = False, f"{type(exc).__name__}: {exc}"
        if done is not None:
            try:
                done(ok, msg)
            except Exception:
                pass

    t = threading.Thread(target=run, name="nonplanar-preset-write", daemon=True)
    t.start()
    return t

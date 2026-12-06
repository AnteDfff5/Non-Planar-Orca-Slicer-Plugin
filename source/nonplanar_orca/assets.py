"""UI files (HTML, JS, CSS) under ``nonplanar_orca/``.

From a source checkout they are read from disk; the single-file build puts
them in :data:`EMBEDDED` (see ``build_plugin.py``).
"""

from __future__ import annotations

import os

#: "ui/settings.html" -> text, filled by the single-file build
EMBEDDED: dict[str, str] = {}

_BASE = os.path.dirname(os.path.abspath(__file__))


def read(name: str) -> str:
    """The asset ``name`` (a path relative to the package, e.g. ``"ui/settings.html"``)."""
    if name in EMBEDDED:
        return EMBEDDED[name]
    with open(os.path.join(_BASE, *name.split("/")), encoding="utf-8") as fh:
        return fh.read()

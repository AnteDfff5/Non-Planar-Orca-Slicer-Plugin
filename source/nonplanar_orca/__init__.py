"""Non-planar printing for stock OrcaSlicer, as a slicing-pipeline plugin.

Everything except :mod:`nonplanar_orca.adapter` and the UI capabilities is a
pure numpy/shapely core that never imports ``orca`` and is tested offline.

Copyright (C) 2026 AnteDfff5, with Claude as co-author.
Licensed under the GNU Affero General Public License v3.0 or later.
"""

__version__ = "0.1.0"
__author__ = "AnteDfff5 (co-author: Claude)"
#: which build this is (the single-file build stamps a short hash of its sources; "dev" when run from the repo)
BUILD = "dev"
#: the installed file's name without .py (set by the single-file build): Orca's key for the plugin
PLUGIN_KEY = ""

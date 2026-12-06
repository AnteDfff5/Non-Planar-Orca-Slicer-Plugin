"""Rewrite Orca's G-code into non-planar G-code.

Per object copy:

* **field remap**: every move of a field-sliced object is subdivided and lifted
  from its layer-space height to the real layer surface; plastic follows the
  real layer thickness (Orca's bead area); travels go over what is printed.
* **insertions**: toolpaths the plugin prints itself (curved shells, curved
  bottoms, re-sliced support, support columns) go after the object's last
  label block in their layer.

Z is managed lazily: the nozzle can be at a height Orca doesn't know about
(``State.real_z``); it is reconciled before the next extrusion and after the
next travel, never by plunging down in place.
"""

from __future__ import annotations

import bisect
import math
import re
import time

import numpy as np
import shapely
import shapely.affinity

from ..notify import trace
from . import extras, guard, supports
from .match import first_layer_boxes, match_labels, place
from .motion import RaisedMap, State, bead_ratio, drop_idle_primes, hold, simplify
from .scan import (Ann, NUM, annotate, cumlen, fmt, is_stop, move_points, moves_points, parse_words, rebuild,
                   scan_moves, strip_z)
from .settings import MachineSettings, ObjectTransform

#: the first line of every file we wrote (Orca can post-process a Bambu file twice)
PROCESSED_MARKER = "; non-planar post-processed by nonplanar-orca-plugin"

_Z_WORD = re.compile(r"\bZ\s*(" + NUM + ")")
_F_WORD = re.compile(r"\bF\s*(" + NUM + ")")
_XY_WORD = re.compile(r"\b[XY]\s*[-+.\d]")





def below_top(z, o: ObjectTransform) -> np.ndarray:
    """Layer-surface heights capped at the part's top (nothing of the part is higher)."""
    z = np.asarray(z, dtype=float)
    return z if o.z_top is None else np.minimum(z, o.z_top)


class Mapped:
    """A field move mapped to real space: points (G-code XY), real Z per point,
    plastic factor per segment, Orca's layer value at its start."""

    __slots__ = ("pts", "z", "fl", "phi0", "ins", "idle", "bad", "zc", "seg")

    def __init__(self, pts, z, fl, phi0, seg=None):
        self.pts, self.z, self.fl, self.phi0 = pts, z, fl, phi0
        self.seg = seg  # XY length of each segment
        self.ins = self.idle = self.bad = None  # support moves: inside the part, holding nothing up, in a gap
        self.zc = None  # support moves: the heights Orca planned them at


class GcodeRewriter:
    #: lowest nozzle height written, above the bed (plus the printer's z offset)
    BED_FLOOR = 0.05

    def __init__(self, settings: MachineSettings, objects: list[ObjectTransform]):
        self.s = settings
        self.transforms = list(objects)
        self.by_name: dict[str, list[ObjectTransform]] = {}
        for o in self.transforms:
            self.by_name.setdefault(o.name, []).append(o)
        self.label_tf: dict[tuple[str, int], ObjectTransform] = {}
        self.warnings: list[str] = []
        self.stats: dict[str, float] = {"moves_remapped": 0, "shells_inserted": 0, "travels_lifted": 0}
        self.max_z_written = -math.inf
        self.min_z_written = math.inf
        self.worst_dip = 0.0

    def bump(self, key: str, n: float = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n

    def tf(self, obj) -> ObjectTransform | None:
        """The transform for a label key ``(name, label id, copy)``."""
        return None if obj is None else self.label_tf.get((obj[0], obj[1]))

    # ================================================================ rewrite
    def calibrate(self, lines: list[str]) -> None:
        """Parse the file, match each label to its object and place each copy."""
        self.lines, self.ann = lines, annotate(lines)
        self.mv = scan_moves(lines, self.s.relative_e)
        self.k_of_line = self.mv.at_line()
        labels = first_layer_boxes(self.mv, self.ann, set(self.by_name))
        self.label_tf = match_labels(labels, self.by_name)
        self.warnings += place(labels, self.label_tf)

    def rewrite(self, text: str) -> str:
        self.calibrate(text.splitlines())
        mv = self.mv
        self._snap_insertions()
        self.extrusions = np.nonzero((mv.de > 0) & (np.abs(mv.end[:, :2] - mv.start[:, :2]).max(axis=1) > 1e-9))[0]
        self._tools_of_lines()
        self._collect_changes()
        self._fan = None
        self.tower_top = -math.inf  # the prime tower's top, as printed so far
        self.pre = self._map_moves()
        has_support = any(a.support for a in self.ann)
        self.sup_idle: set[int] = supports.idle_structures(self) if has_support else set()
        if has_support:
            supports.reslice(self)
            supports.columns(self)
        out = self._emit_all()
        return self._finish(out)

    #: a filament change: T<n>, on the H2D with its nozzle (T1 H-1); not T255/T1000/T65535 (unload, others)
    _TOOL = re.compile(r"^T(\d{1,2})(?:\s+[A-Z][-+]?\d*\.?\d*)*\s*(?:;|$)")
    _TWO_NOZZLES = re.compile(r"^(?:T\d{1,2}|M620\s+S\d{1,2}A)\s+H[-+]?\d", re.I)

    def _tools_of_lines(self) -> None:
        """The filament loaded at each line (Orca's T commands; 0 before the first)."""
        cur, tools = 0, []
        for ln in self.lines:
            m = self._TOOL.match(ln.strip())
            if m:
                cur = int(m.group(1))
            tools.append(cur)
        self._tool_line = tools

    _CHANGE_OPEN = re.compile(r"^M620\s+S(\d{1,2})A\b", re.I)

    def _collect_changes(self) -> None:
        """Orca's filament changes in the print (Bambu: M620 S<n>A ... T<n> ... M621 S<n>A), by
        (from, to): the plugin copies one when it prints support in another filament than the one
        loaded (with the lifts raised over what is printed by then)."""
        self._changes: dict = {}
        self._tower_src: dict = {}  # (from, to) -> Orca's prime tower lines after that change, or None
        for a, b, n, _own in self._change_spans(self.lines, 600, True):
            key = (self._tool_line[a - 1] if a > 0 else 0, n)
            if key not in self._changes:
                self._changes[key] = (self.lines[a:b + 1], self._tower_purge(b + 1))
                self._tower_src[key] = self._tower_section(a, b + 1)

    def _change_spans(self, lines: list[str], window: int, blanks: bool, own: str | None = None) -> list:
        """The filament changes (M620 S<n>A ... M621 S<n>A) after the first object: (first line, last line,
        filament changed to, the plugin's own: ``own`` on one of the 3 lines before it). Each starts with
        the M1007/G392 lines before it and ends past the G392/M1007 (and blank, with ``blanks``) lines after
        its M621 and, unless the plugin's, with what its template goes on with (the H2S's AMS checks)."""
        first = next((i for i, ln in enumerate(lines) if ln.startswith("; printing object")), len(lines))
        spans, i = [], first
        while i < len(lines):
            m = self._CHANGE_OPEN.match(lines[i].strip())
            if not m:
                i += 1
                continue
            n = int(m.group(1))
            close = next((j for j in range(i + 1, min(i + window, len(lines)))
                          if re.match(rf"^M621\s+S{n}A\b", lines[j].strip(), re.I)), None)
            if close is None:
                i += 1
                continue
            a = i
            while a - 1 > first and lines[a - 1].strip().upper().startswith(("M1007 S0", "G392 S0")):
                a -= 1
            b = close
            while b + 1 < len(lines) and (lines[b + 1].strip().upper().startswith(("G392 S0", "M1007 S1"))
                                          or (blanks and not lines[b + 1].strip())):
                b += 1
            mine = own is not None and any(lines[k].startswith(own) for k in range(max(a - 3, 0), a))
            if not mine:
                b = self._template_end(lines, b + 1) - 1
            spans.append((a, b, n, mine))
            i = b + 1
        return spans

    _MOVE_XY = re.compile(r"^G[01]\b[^;]*[XY]\s*[-+]?\d*\.?\d", re.I)

    def _template_end(self, lines: list[str], j0: int) -> int:
        """Where a filament change's own G-code ends after its M621 (the H2S goes on: a block the
        printer runs only if a flag is set, parking at the back, then AMS checks): at Orca's first plain
        move sideways after it (its travel to the prime tower or the part), or what Orca prints next."""
        cond = 0
        for j in range(j0, min(j0 + 200, len(lines))):
            t = lines[j].strip()
            code = t.split(";", 1)[0].strip()
            if re.match(r"M622\s+J", code, re.I):
                cond += 1
            elif code.upper().startswith("M623") and cond:
                cond -= 1
            elif not cond and (self._MOVE_XY.match(code) or t.startswith(
                    ("; printing object", "; WIPE_TOWER_END", "; CP_TOOLCHANGE_WIPE", "; FEATURE", ";TYPE:"))
                    or self._CHANGE_OPEN.match(t)):
                return j
        return j0

    def _tower_section(self, a: int, j0: int):
        """Orca's prime tower lines right after a change (from line ``j0`` to its WIPE_TOWER_END): the
        new filament's purge and priming there. (lines, the tower layer's height, XY box, line width);
        None without one."""
        lines, sec = self.lines, None
        for j in range(j0, min(j0 + 5000, len(lines))):
            t = lines[j].strip()
            if t.startswith("; printing object") or self._CHANGE_OPEN.match(t):
                return None
            if t.startswith("; WIPE_TOWER_END"):
                sec = lines[j0:j + 1]
                break
        if sec is None:
            return None
        z0, x, y, z, pts = None, None, None, None, []
        for ln in sec:
            code = ln.split(";", 1)[0].strip()
            if not code.startswith(("G0", "G1", "G2", "G3")):
                continue
            w = {k: float(v) for k, v in re.findall(r"([XYZE])\s*([-+]?\d*\.?\d+)", code)}
            nx, ny, z = w.get("X", x), w.get("Y", y), w.get("Z", z)
            if w.get("E", 0.0) > 0 and nx is not None and ny is not None and x is not None and y is not None \
                    and (nx, ny) != (x, y):
                pts += [(x, y), (nx, ny)]
                if z0 is None:
                    z0 = z  # the tower's layer: where Orca prints on it (not a lift before it)
            x, y = nx, ny
        if z0 is None or len(pts) < 2:
            return None
        P = np.asarray(pts)
        width = 0.5
        for j in range(a - 1, max(a - 60, 0), -1):
            m = re.match(r"^;\s*(?:LINE_WIDTH|WIDTH):\s*([\d.]+)", lines[j].strip())
            if m:
                width = float(m.group(1))
                break
        return sec, z0, (float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())), width

    def _orca_tower(self) -> list:
        """Orca's prime tower extrusions: (line, height), in file order."""
        if getattr(self, "_tower_moves", None) is None:
            mv, out = self.mv, []
            for li, k in sorted(self.k_of_line.items()):
                if float(mv.de[k]) > 0 and "tower" in self.ann[li].feature.lower() and self._moves_xy(k):
                    out.append((li, float(mv.end[k][2])))
            self._tower_moves = out
        return self._tower_moves

    def _tower_layer(self) -> float:
        zs = sorted({round(z, 3) for _li, z in self._orca_tower()})
        d = [b - a for a, b in zip(zs, zs[1:]) if 0.02 < b - a <= 1.0]
        return float(np.median(d)) if d else 0.2

    def _tower_heights(self, t, tool):
        """Where the plugin's change to ``t`` and back to ``tool`` print Orca's tower lines: one layer over
        the tower as printed so far (the back change's too, unless its lines lie on the first's: a
        layer more). None when they can't: no tower lines of Orca's to copy, Orca prints tower at or
        under those heights later, or what is printed near the tower is too tall for the head there."""
        s = self.s
        a_, b_ = self._tower_src.get((tool, t)), self._tower_src.get((t, tool))
        if not s.tower_prime or a_ is None or b_ is None or not math.isfinite(self.tower_top):
            return None
        h = self._tower_layer()
        z1 = self.tower_top + h
        ba, bb = a_[2], b_[2]
        apart = ba[2] < bb[0] or bb[2] < ba[0] or ba[3] < bb[1] or bb[3] < ba[1]
        z2 = z1 if apart else z1 + h
        if any(li > self.li and z <= max(z1, z2) + 0.05 for li, z in self._orca_tower()):
            self.bump("tower_not_free")
            return None
        box = (min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3]))
        if not self._head_clear(box, z1):
            self.bump("tower_head_blocked")
            return None
        return z1, z2

    def _head_clear(self, box, z: float) -> bool:
        """Nothing printed so far reaches the head while the nozzle prints in ``box`` at ``z``: within the
        head's reach, the 45 deg pyramid above the nozzle; across the bed under the gantry, its height."""
        s, rm = self.s, self.raised
        rm._flush()
        if rm.h is None:
            return True
        R = s.head_radius
        x0, y0, x1, y1 = box
        reach = max(R, 1.0)
        i0 = max(int((x0 - reach - rm.lo) // rm.res), 0)
        i1 = min(int((x1 + reach - rm.lo) // rm.res) + 1, rm.n - 1)
        j0 = max(int((y0 - reach - rm.lo) // rm.res), 0)
        j1 = min(int((y1 + reach - rm.lo) // rm.res) + 1, rm.n - 1)
        if i0 > i1 or j0 > j1:
            return True
        H = rm.h[i0:i1 + 1, j0:j1 + 1]
        xs = rm.lo + (np.arange(i0, i1 + 1) + 0.5) * rm.res
        ys = rm.lo + (np.arange(j0, j1 + 1) + 0.5) * rm.res
        dx = np.maximum(np.maximum(x0 - xs, xs - x1), 0.0)
        dy = np.maximum(np.maximum(y0 - ys, ys - y1), 0.0)
        d = np.hypot(dx[:, None], dy[None, :])
        near = (d <= R) & (d > rm.res)  # the tower itself is under the nozzle, lower than it
        if np.any(near & (H > z + s.head_nozzle + d + 0.05)):
            return False
        if s.gantry_height > 0:
            band = (np.abs(dy) <= R)[None, :] & np.isfinite(H)
            whole = rm.h[:, j0:j1 + 1]
            if np.any(np.isfinite(whole) & (whole > z + s.gantry_height) & np.broadcast_to(band[:1, :], whole.shape)):
                return False
        return True

    def _tower_purge(self, j0: int) -> float:
        """How much filament Orca pushes on its prime tower right after a change (from line ``j0``):
        the purge it does there instead of into the chute."""
        lines, tot = self.lines, 0.0
        for j in range(j0, min(j0 + 5000, len(lines))):
            ln = lines[j].strip()
            if ln.startswith(("; WIPE_TOWER_END", "; printing object")) or self._CHANGE_OPEN.match(ln):
                break
            code = ln.split(";", 1)[0]
            if code.startswith(("G1", "G2", "G3")) and re.search(r"[XY]", code):
                ev = re.search(r"\bE\s*([-+]?\d*\.?\d+)", code)
                if ev and float(ev.group(1)) > 0:
                    tot += float(ev.group(1))
        return tot

    FLUSH_MARGIN = 0.2  # the plugin's changes purge this much more than Orca's chute and tower together
    FLUSH_MIN = 30.0  # mm of filament, at least
    FLUSH_CHUNK = 45.0  # mm: longer purges in parts with a wipe between (as Orca's A1 change does)

    @staticmethod
    def _chute_flush(src: list[str]) -> float:
        """How much Orca's change ``src`` purges into the chute (its FLUSH sections)."""
        present, inside = 0.0, False
        for ln in src:
            t = ln.strip()
            if t.startswith("; FLUSH_START"):
                inside = True
            elif t.startswith("; FLUSH_END"):
                inside = False
            elif inside and t.startswith("G1"):
                ev = re.search(r"\bE\s*([-+]?\d*\.?\d+)", t.split(";", 1)[0])
                if ev and float(ev.group(1)) > 0:
                    present += float(ev.group(1))
        return present

    def _with_purge(self, src: list[str], tower: float) -> tuple[list[str], float]:
        """``src`` (Orca's change) purging everything into the chute: Orca purges part of it, or all,
        on its prime tower after the change, and the plugin's own changes have no tower. The rest (and
        a margin) is added where Orca's change purges (before its M629), at its flush temperature and
        speed; returns the change and how much it adds (mm of filament)."""
        present = self._chute_flush(src)
        total = max((present + tower) * (1.0 + self.FLUSH_MARGIN), self.FLUSH_MIN)
        extra = total - present
        if extra <= 0.05:
            return list(src), 0.0
        feed, temp = 300.0, None
        for ln in src:
            m = re.match(r"^M620\.10\s+A1\b(.*)", ln.strip(), re.I)
            if m:
                fm, tm = re.search(r"\bF([\d.]+)", m.group(1)), re.search(r"\bT(\d+)", m.group(1))
                feed = float(fm.group(1)) if fm else feed
                temp = int(tm.group(1)) if tm else None
        at = next((i for i in range(len(src) - 1, -1, -1) if re.match(r"^M629\s*(?:;|$)", src[i].strip())), None)
        if at is None:
            at = next((i for i, ln in enumerate(src) if re.match(r"^M621\s+S", ln.strip())), len(src))
        wipe = ["M400", "M106 P1 S178", "M400 S3"] + ["G1 X-38.2 F18000", "G1 X-48.2 F3000"] * 3 + ["M400", "M106 P1 S60"]
        add = [f"; non-planar: purge into the chute ({fmt(extra, 1)} mm more than Orca's change here: Orca purges "
               f"the rest on its prime tower, and the plugin's own changes have none)", "M400"]
        if temp is not None and present <= 0:
            add.append(f"M109 S{temp}")
        add.append("M106 P1 S60")
        left, first = extra, True
        while left > 0.05:
            c = min(left, self.FLUSH_CHUNK)
            if present > 0 or not first:
                add += wipe
            add.append("; FLUSH_START")
            for _ in range(5):
                add += [f"G1 E{fmt(c * 0.18, 4)} F{fmt(feed, 3)}", f"G1 E{fmt(c * 0.02, 4)} F50"]
            add += ["; FLUSH_END", "G1 E-2 F1800", "G1 E2 F300", "M400"]
            left -= c
            first = False
        out = src[:at] + add + src[at:]
        out = [re.sub(r"(\bL)[\d.]+", lambda q: q.group(1) + fmt(total, 4), ln, count=1)
               if re.match(r"^M620\.10\s+A1\b", ln.strip(), re.I) else ln for ln in out]
        return out, extra

    def _change(self, to_tool, from_tool, tower_z=None):
        """A copy of Orca's change from ``from_tool`` to ``to_tool`` (its lifts at least 3 mm over
        everything printed by now) and where it leaves the nozzle; None without one to copy. With
        ``tower_z``, Orca's prime tower lines after it follow at that height (Orca's own purge and
        priming); without, all of the purge goes into the chute."""
        if to_tool is None or from_tool is None or not self.st.relative_e or self.s.firmware_retract:
            return None
        got = self._changes.get((from_tool, to_tool))
        if got is None:
            return None
        if any(self._TWO_NOZZLES.match(ln.strip()) for ln in got[0]):
            # two nozzles (H2D): Orca heats the other one before its own change and parks it after; a copy
            # elsewhere would change filament on a cold nozzle or leave one hot
            self.two_nozzles = True
            return None
        tower = self._tower_src.get((from_tool, to_tool)) if tower_z is not None else None
        src = got[0] if tower is not None else self._with_purge(*got)[0]
        self.raised._flush()
        top = float(np.max(self.raised.h)) if self.raised.h is not None else 0.0
        top = max(top, self.max_z_written if math.isfinite(self.max_z_written) else 0.0) + 3.0
        out = [f"; non-planar: filament change to T{to_tool}, copied from Orca's, for support in that filament"]
        x, y, z, absolute = self.st.x, self.st.y, self.st.z, True
        pulled, cond = 0.0, 0  # its retraction after its last push (not counting what the printer may skip)
        for ln in src:
            code = ln.split(";", 1)[0].strip()
            head = code.split(None, 1)[0].upper() if code else ""
            if head == "M73":
                continue  # Orca's progress at its own change
            if head == "M622" and re.match(r"M622\s+J", code, re.I):
                cond += 1
            elif head == "M623" and cond:
                cond -= 1
            if head in ("G90", "G91"):
                absolute = head == "G90"
            if head in ("G0", "G1") and not cond:
                ev = re.search(r"\bE\s*([-+]?\d*\.?\d+)", code)
                if ev:
                    e = float(ev.group(1))
                    pulled = 0.0 if e > 0 else pulled - e
            if head in ("G0", "G1", "G2", "G3") and absolute:
                w = {k: float(v) for k, v in re.findall(r"([XYZ])\s*([-+]?\d*\.?\d+)", code)}
                if "Z" in w and "X" not in w and "Y" not in w and w["Z"] < top:  # its lift: over what is printed
                    ln = re.sub(r"(Z\s*)[-+]?\d*\.?\d+", lambda q: q.group(1) + fmt(top), code, count=1) \
                        + " ; non-planar: lift over the print"
                    w["Z"] = top
                x, y, z = w.get("X", x), w.get("Y", y), w.get("Z", z)
            out.append(ln)
        if tower is not None:
            sec, z0, _box, width = tower
            dz = tower_z - z0
            s = self.s
            out += [f"; non-planar: Orca's prime tower lines for this change, one layer over the tower ({fmt(tower_z)})",
                    *(["; FEATURE: Prime tower", f"; LINE_WIDTH: {fmt(width)}",
                       f"; LAYER_HEIGHT: {fmt(self._tower_layer())}"] if s.bbl_tags else
                      [";TYPE:Prime tower", f";WIDTH:{fmt(width)}", f";HEIGHT:{fmt(self._tower_layer())}"])]
            for ln in sec:
                code = ln.split(";", 1)[0].strip()
                head = code.split(None, 1)[0].upper() if code else ""
                if head == "M73" or ln.strip().startswith(("; WIPE_TOWER_END", "; WIPE_TOWER_START")):
                    continue
                if head in ("G0", "G1", "G2", "G3"):
                    ev = re.search(r"\bE\s*([-+]?\d*\.?\d+)", code)
                    if ev:
                        e = float(ev.group(1))
                        pulled = 0.0 if e > 0 else pulled - e
                    w = {k: float(v) for k, v in re.findall(r"([XYZ])\s*([-+]?\d*\.?\d+)", code)}
                    if "Z" in w:
                        # the tower's layer and the hops over it move up with it; a higher lift (a parking
                        # move) goes over everything printed by now, as the change's own lifts
                        w["Z"] = w["Z"] + dz if w["Z"] <= z0 + 0.6 else max(w["Z"] + dz, top)
                        code = re.sub(r"(Z\s*)[-+]?\d*\.?\d+", lambda q: q.group(1) + fmt(w["Z"]), code, count=1)
                        ln = code + " ; non-planar: on top of the tower"
                    x, y, z = w.get("X", x), w.get("Y", y), w.get("Z", z)
                out.append(ln)
        out.append(f"; non-planar: end of filament change to T{to_tool}")
        return out, (x, y, z), pulled

    def _purge_of(self, to_tool, from_tool) -> float:
        got = self._changes.get((from_tool, to_tool))
        return self._with_purge(*got)[1] if got is not None else 0.0

    def _retracted_travel(self, moves: list[str], run: float) -> list[str]:
        """A travel the plugin lifts or makes on its own (after support it left out): retracted as Orca
        does for one that long, when the filament isn't already pulled back (it strings otherwise)."""
        s = self.s
        if self.st.retracted or run <= s.retract_min_travel or not (s.retract_length > 0 or s.firmware_retract):
            return moves
        self.bump("travels_retracted")
        return [self._retract()] + moves + [self._unretract()]

    def tool_at(self, k: int) -> int:
        """The filament Orca prints move ``k`` with."""
        return self._tool_line[int(self.mv.line[k])]

    def tool_layers(self, o) -> dict:
        """filament -> the layer keys where object ``o`` has a section printed with it."""
        out: dict = {}
        for li, a in enumerate(self.ann):
            if a.obj is not None and is_stop(self.lines[li]) and self.tf(a.obj) is o:
                out.setdefault(self._tool_line[li], set()).add(round(a.layer_z, 3))
        return out

    def _snap_insertions(self) -> None:
        """Orca writes no label for an object in a layer where it prints nothing
        (the top layers under a curved region): an insertion goes to the next
        layer the object prints in, or its last one."""
        printed: dict[int, set] = {}
        for raw, a in zip(self.lines, self.ann):
            if a.obj is not None and is_stop(raw):
                o = self.tf(a.obj)
                if o is not None:
                    printed.setdefault(id(o), set()).add(round(a.layer_z, 3))
        for o in self.transforms:
            zs = sorted(printed.get(id(o), ()))
            if not zs:
                continue
            for attr in ("shells_after_z", "obstacles_after_z"):
                moved: dict = {}
                for z, items in getattr(o, attr).items():
                    later = [v for v in zs if v >= z - 1e-6]
                    moved.setdefault(later[0] if later else zs[-1], []).extend(items)
                if attr == "shells_after_z":
                    for v in moved.values():
                        v.sort(key=lambda s: (s.component, -s.index))
                setattr(o, attr, moved)

    # ========================================================= field mapping
    def _map_moves(self) -> dict[int, Mapped]:
        """Every field move of every object mapped at once (per object, vectorised)."""
        mv, ann, ms = self.mv, self.ann, self.s.max_segment
        jobs: dict[int, tuple] = {}
        for k in range(len(mv.line)):
            if mv.relative[k]:
                continue
            a = ann[int(mv.line[k])]
            o = self.tf(a.obj)
            if o is None or o.z_of is None:
                continue
            s, e = mv.start[k], mv.end[k]
            if abs(e[0] - s[0]) < 1e-9 and abs(e[1] - s[1]) < 1e-9:
                continue
            sup = a.support
            jobs.setdefault(id(o), (o, []))[1].append((k, o.offsets.get(a.obj[2], (0.0, 0.0)), 0.5 * a.height,
                                                       sup and mv.de[k] > 0, sup and o.support_flat))
        pre: dict[int, Mapped] = {}
        for o, items in jobs.values():
            K = np.fromiter((it[0] for it in items), dtype=np.int64, count=len(items))
            S, E = mv.start[K], mv.end[K]
            P, n = moves_points(mv.arc[K], mv.ij[K], S, E, ms)
            starts = np.cumsum(n) - n
            PHI = np.repeat(S[:, 2], n)
            for i in np.nonzero(E[:, 2] != S[:, 2])[0]:  # Orca may slope Z inside a move
                cl = cumlen(P[starts[i]:starts[i] + n[i]])
                PHI[starts[i]:starts[i] + n[i]] = S[i, 2] + (E[i, 2] - S[i, 2]) * cl / max(cl[-1], 1e-12)
            OFF, HALF, SUP, FLAT = ([it[j] for it in items] for j in (1, 2, 3, 4))
            OFF = np.repeat(np.asarray(OFF, dtype=float), n, axis=0)
            XO, YO = P[:, 0] - OFF[:, 0], P[:, 1] - OFF[:, 1]
            if o.z_of_owned is not None:
                Z = np.asarray(o.z_of_owned(XO, YO, PHI, PHI - np.repeat(HALF, n)), dtype=float)
            else:
                Z = np.asarray(o.z_of(XO, YO, PHI), dtype=float)
            flat = np.repeat(np.asarray(FLAT, dtype=bool), n)
            ZC = Z  # the heights the support checks use
            if flat.any() and o.support_z_of is not None:  # flat supports: the flat base layers
                ZC = Z.copy()
                ZC[flat] = np.asarray(o.support_z_of(XO[flat], YO[flat], PHI[flat]), dtype=float)
                if not o.support_reslice:
                    Z = ZC
                # re-sliced trees: Orca's own lines are left out and printed again; the nozzle stays on the
                # layer's surface (Z) when it passes over them, not at Orca's planned height (ZC)
            ends = starts + n
            last = np.zeros(len(P), dtype=bool)
            last[ends - 1] = True
            a_ = np.nonzero(~last)[0]  # every point but a move's last starts a segment
            mx, my, mz = 0.5 * (XO[a_] + XO[a_ + 1]), 0.5 * (YO[a_] + YO[a_ + 1]), 0.5 * (Z[a_] + Z[a_ + 1])
            SEG = np.hypot(P[a_ + 1, 0] - P[a_, 0], P[a_ + 1, 1] - P[a_, 1])
            FL = np.asarray(o.flow_of(mx, my, mz), dtype=float) if o.flow_of is not None else np.ones(len(a_))
            fa = flat[a_]
            if fa.any() and o.support_flow is not None:
                FL[fa] = np.asarray(o.support_flow(mx[fa], my[fa], mz[fa]), dtype=float)
            sup = np.repeat(np.asarray(SUP, dtype=bool), n)
            ins = idle = bad = None
            if sup.any():  # every support move checked at once (tree support is thousands of tiny moves)
                idx = np.nonzero(sup)[0]
                zo = ZC[idx] - o.z_shift
                ins, idle, bad = (np.zeros(len(Z), dtype=bool) for _ in range(3))
                if o.inside is not None:  # at the bead's middle: an interface with no gap (Top Z distance 0)
                    # has its top on the part's underside and is not in the part
                    # (only where Orca planned it on the real part, at its own heights: elsewhere the heights are
                    # mapped and the nozzle's own height is the one that must stay out)
                    zmid = zo - np.repeat(np.asarray(HALF, dtype=float), n)[idx] if o.support_reslice else zo
                    ins[idx] = np.asarray(o.inside(XO[idx], YO[idx], zmid), dtype=bool)
                if o.support_needed is not None:
                    idle[idx] = ~np.asarray(o.support_needed(XO[idx], YO[idx], zo), dtype=bool)
                bad[idx] = ZC[idx] < self.s.z_offset + self.BED_FLOOR
                if o.support_reslice:  # all of Orca's support is printed again, re-sliced into the plugin's layers
                    bad[idx] = True
                if o.phi_of is not None and (not o.support_flat or o.support_reslice):
                    # mapped into a cut plane's gap: the round trip fails (it would pile up on the plane)
                    bad[idx] |= np.abs(np.asarray(o.phi_of(XO[idx], YO[idx], Z[idx]), dtype=float) - PHI[idx]) > 0.02
            seg_off = 0
            for (k, _off, _h, s_, _f), s0, e0 in zip(items, starts, ends):
                m = Mapped(P[s0:e0], Z[s0:e0], FL[seg_off:seg_off + (e0 - s0 - 1)], float(PHI[s0]),
                           SEG[seg_off:seg_off + (e0 - s0 - 1)])
                seg_off += e0 - s0 - 1
                if s_:
                    m.ins, m.idle, m.bad = ins[s0:e0], idle[s0:e0], bad[s0:e0]
                    m.zc = ZC[s0:e0]  # Orca's planned height (re-sliced trees: the real height it planned for)
                pre[k] = m
        return pre

    def planned_drop(self, k: int) -> np.ndarray | None:
        """Which points of support extrusion ``k`` are left out (None: none)."""
        m = self.pre.get(k)
        if m is None or m.ins is None:
            return None
        drop = m.ins | m.idle | m.bad
        if k in self.sup_idle:
            drop = np.ones(len(drop), dtype=bool)
        if drop.any() and not drop.all():
            drop = supports.drop_short_runs(drop, m.pts, supports.MIN_PIECE)
        return drop if drop.any() else None

    # ================================================================== emit
    def _emit_all(self) -> list[str]:
        lines, ann, mv = self.lines, self.ann, self.mv
        last_stop: dict = {}
        all_stops: set = set()
        for li, a in enumerate(ann):
            if a.obj is not None and is_stop(lines[li]):
                last_stop[(a.obj, a.layer, round(a.layer_z, 3))] = li
                all_stops.add(li)
        last_stop = set(last_stop.values())
        self._emitted_shells: set = set()
        out = [PROCESSED_MARKER]
        self.st = st = State(relative_e=self.s.relative_e)
        self.obstacles: list = []
        self.raised = RaisedMap()
        self.printed: list | None = [] if any(a.support for a in ann) else None
        self.want_f = self.out_f = None
        self.skip_from: tuple | None = None  # where the nozzle really is while Orca's left-out support is skipped
        self.started = False  # past the printer's start G-code (the first object label)
        self.z_unknown = False  # the printer moved the nozzle itself (G39...): the next Z line runs as written
        self.z_floor = None  # ... but not below this
        self.cond_depth, self.cond_from = 0, None  # inside a block the printer runs only if a flag is set
        # flat material matters only to travels planned over it
        need_raised = any(o.z_of is not None or o.shells_after_z or o.wave is not None or o.obstacles_after_z
                          for o in self.transforms)
        t0 = time.monotonic()
        t_note = t0 + 10.0
        for li, raw in enumerate(lines):
            if not li % 20000 and li and time.monotonic() > t_note:
                t_note = time.monotonic() + 10.0
                trace(f"G-code rewrite {100.0 * li / len(lines):.0f} % ({li} of {len(lines)} lines, "
                      f"{time.monotonic() - t0:.0f} s)")
            self.li, a = li, ann[li]
            if not self.started and raw.startswith("; printing object"):
                self.started = True
            k = self.k_of_line.get(li)
            if k is None:
                if li in all_stops:  # a section of an object ends: what goes in it (its filament), or all that's left
                    self._insert_after(out, a, last=li in last_stop, tool=self._tool_line[li])
                    out.append(raw)
                    continue
                code = raw.split(";", 1)[0].strip()
                if code:
                    head = code.split(None, 1)[0].upper()
                    if head == "M107" or head == "M106" and not re.search(r"\bP[1-9]", code, re.I):
                        if self.cond_depth == 0:
                            self._fan = code  # the part fan: set back after a filament change the plugin adds
                    if head == "M622" and re.match(r"M622\s+J", code, re.I):
                        if self.cond_depth == 0:  # the printer may skip what follows (timelapse off...)
                            self.cond_from = (st.x, st.y, st.cmd_z, st.real_z)
                        self.cond_depth += 1
                    elif head == "M623" and self.cond_depth > 0:
                        self.cond_depth -= 1
                        if self.cond_depth == 0:
                            self._emit(out, self._back_from_block(), fix=False)
                    elif re.match(r"G(28|29|39|380)\b", head):
                        # the printer moves the nozzle itself (homing, levelling, Bambu's clumping check
                        # presses it onto the plate): its height is unknown now, as low as the plate;
                        # the lift Orca writes after it must run (it was dropped as "height managed"), but
                        # never below where the nozzle was: Bambu's G39.3 checks the nozzle where it is,
                        # and Orca's lift after it is its flat layer's height, under a tilted part's top
                        z_was = st.z
                        if "." in head and self.started:  # in place: over the print, as Orca's lift before it
                            need = self.raised.max_along(st.x, st.y, st.x, st.y)
                            if need is not None and need + 0.4 > z_was + 1e-6:
                                z_was = need + 0.4
                                self._emit(out, [self._zmove(z_was, "over the print for the printer's check")],
                                           fix=False)
                        # in place: not lower after it (G39 & co. move it away, to the plate's corner: as written)
                        self.z_floor = z_was if self.started and "." in head else None
                        st.real_z, st.cmd_z = None, 0.0
                        self.z_unknown = True
                    if self.started and not self.s.bbl_tags and self._moves_head(head):
                        # a macro or pause the printer runs itself (Klipper's timelapse park, M600...): the plugin
                        # can't see where it moves the nozzle, so it starts over everything printed
                        self._emit(out, self._over_everything(f"over everything printed, for the printer's own {head}"),
                                   fix=False)
                    if head in ("G90", "G91", "M82", "M83", "G92"):
                        st.mode(head, parse_words(code[len(head):]))
                    elif head in ("G10", "G11") and not re.search(r"\b[PRSLXYZ][-+]?\d", code[len(head):], re.I):
                        # firmware retraction (RepRapFirmware's G10 P.. S.. R.. sets temperatures and offsets)
                        st.retracted = head == "G10"
                    elif len(head) > 1 and head[0] == "T" and head[1:].isdigit():
                        self.s.use_tool(int(head[1:]))  # per-filament values for what we insert
                out.append(raw)
                continue
            self.k = k
            w = mv.words[k]
            if "F" in w:
                self.want_f = w["F"]
            de = float(mv.de[k])
            if not mv.relative[k] and "E" in w:
                if de < -1e-9:
                    st.retracted = True
                elif de > 1e-9:
                    st.retracted = False
            o = self.tf(a.obj)
            if mv.relative[k] or not self.started:
                # relative moves (custom G-code blocks) and the printer's start G-code before the first
                # object: never rewritten (owner's A1: lifts written as absolute heights inside Bambu's
                # relative purge-line wipe). Only Orca's E bookkeeping goes on.
                if st.real_z is not None and "Z" in w:  # where the nozzle really ends up
                    st.real_z = st.real_z + w["Z"] if mv.relative[k] and st.absolute else None
                st.moved(mv.end[k], w)
                out.append(st.shift_e_word(raw, w) if "E" in w else raw)
                continue
            field = o is not None and o.z_of is not None
            if de > 0 and not field and "tower" in a.feature.lower() and self._moves_xy(k):
                # printed on the tower (not the purge in Orca's change, which goes under the tower's tag too)
                self.tower_top = max(self.tower_top, float(mv.end[k][2]))
            if need_raised and not field and de > 0:
                self._record_planar(k, a)
            if self.skip_from is not None and not field and self._moves_xy(k):
                if de < 0:  # the wipe after the left-out support: its retraction only
                    self._emit(out, self._skip(k, de))
                    continue
                self._emit(out, self._resume())
            if o is not None and not field:
                handled = extras.planar_move(self, k, o, a, raw)
                if handled is not None:
                    self._emit(out, handled)
                    continue
            if field:
                off = o.offsets.get(a.obj[2])
                if off is None:
                    off = (0.0, 0.0)
                    if not o.offsets:
                        self.warnings.append(f"object {o.name!r}: no placement found, assuming zero offset")
                        o.offsets[a.obj[2]] = off
                self._emit(out, self._field(k, o, off, raw, a))
            else:
                res = self._plain(k, raw)
                if len(res) == 1 and res[0] is raw and self.out_f == self.want_f:
                    out.append(raw)  # untouched, feed already right
                else:
                    self._emit(out, res, original=raw)
        if st.real_z is not None and abs(st.real_z - st.cmd_z) > 1e-6:
            out.append(f"G1 Z{fmt(max(st.real_z, st.cmd_z))} ; non-planar: final height")
        self._drop_idle_changes(out)
        self._push_back(out)
        self._merge_empty_layers(out)
        # the last check: no move without plastic goes into what is printed
        start = next((i for i, ln in enumerate(out) if ln.startswith("; printing object")), len(out))
        out[:], fixed = guard.guard(out, self.s.travel_lift, self.s.z_feed, start)
        if fixed:
            self.stats["moves_lifted_by_check"] = self.stats.get("moves_lifted_by_check", 0) + fixed
        return out

    def _change_blocks(self, out: list[str]) -> list[tuple[int, int, int, bool]]:
        """The filament changes in ``out``: (first line, last line, filament changed to, the plugin's own)."""
        return self._change_spans(out, 900, False, "; non-planar: filament change to")

    def _drop_idle_changes(self, out: list[str]) -> None:
        """Orca's change to a filament and back that has nothing of an object to print in it any more
        (its support goes in elsewhere, with the plugin's own change) is left out: the owner's A1
        changed to PETG and back for nothing, before the plugin's change for the interface. Orca's
        prime tower lines between them print with the filament loaded."""
        blocks = self._change_blocks(out)
        if len(blocks) < 2:
            return
        tool = 0  # the filament loaded at the first object: the start G-code's last T
        for ln in out[:blocks[0][0]]:
            if ln.startswith("; printing object"):
                break
            m = self._TOOL.match(ln.strip())
            if m:
                tool = int(m.group(1))
        drop, k = [], 0
        while k < len(blocks):
            a, b, n, own = blocks[k]
            if (not own and tool is not None and k + 1 < len(blocks) and not blocks[k + 1][3]
                    and blocks[k + 1][2] == tool and n != tool):
                a2, b2 = blocks[k + 1][0], blocks[k + 1][1]
                label, idle = False, True
                for ln in out[b + 1:a2]:
                    if ln.startswith("; printing object"):
                        label = True
                    elif ln.startswith("; stop printing object"):
                        label = False
                    elif (label and self._EXTRUDES.match(ln)) or ln.startswith("; non-planar: filament change") \
                            or re.match(r"^M10[49]\s+S", ln.strip()):  # prints there, or sets its temperature
                        idle = False
                        break
                if idle:
                    drop += [(a, b, n), (a2, b2, tool)]
                    k += 2
                    continue
            tool = n
            k += 1
        for a, b, n in sorted(drop, reverse=True):
            out[a:b + 1] = [f"; non-planar: Orca's change to T{n} left out: nothing of an object prints in that "
                            f"filament here any more"]
        if drop:
            self.bump("filament_changes_left_out", len(drop))

    _PUSH = "; non-planar: the filament change's retraction, undone at the next print: "

    def _push_back(self, out: list[str]) -> None:
        """After a filament change the plugin added, the filament is pulled back by the change's own
        retraction (Orca undoes it at its prime tower): pushed back just before the next line that
        prints, there. Another change first loads the filament afresh."""
        if not any(ln.startswith(self._PUSH) for ln in out):
            return
        res, debt = [], 0.0
        feed = f"F{fmt(self.s.deretract_speed * 60, 0)}"
        for ln in out:
            if ln.startswith(self._PUSH):
                debt += float(ln[len(self._PUSH):].split()[0])
            elif debt > 0:
                if ln.startswith("; non-planar: filament change to") or self._CHANGE_OPEN.match(ln.strip()):
                    debt = 0.0
                elif self._EXTRUDES.match(ln):
                    res.append(f"G1 E{fmt(debt, 5)} {feed} ; non-planar: back after the filament change")
                    debt = 0.0
            res.append(ln)
        out[:] = res

    _LAYER_TAGS = ("; CHANGE_LAYER", ";LAYER_CHANGE")

    def _bambu_layer_tags(self) -> bool:
        """Orca's layer-change tag in this file: Bambu's `; CHANGE_LAYER` or `;LAYER_CHANGE` (as the file
        has it, whatever the printer's name says)."""
        v = getattr(self, "_bbl_lc", None)
        if v is None:
            v = self.s.bbl_tags
            for ln in self.lines:
                if ln.startswith(self._LAYER_TAGS):
                    v = ln.startswith("; CHANGE_LAYER")
                    break
            self._bbl_lc = v
        return v
    _EXTRUDES = re.compile(r"^G[0-3]\b[^;]*[XY][^;]*\bE(?!-)\d*\.?\d")

    def _merge_empty_layers(self, out: list[str]) -> None:
        """A layer left with nothing printed (Orca's support-only layer, its support printed flat
        elsewhere) loses its layer-change tag, a comment only Orca reads: its preview shows it with the
        layer before. An empty layer made Orca's move slider drop to 0 when the layer slider was
        dragged across it, and the preview went dark."""
        idx = [i for i, ln in enumerate(out) if ln.startswith(self._LAYER_TAGS)]
        for a, b in zip(idx[1:], idx[2:] + [len(out)]):  # never the first layer
            if not any(self._EXTRUDES.match(ln) for ln in out[a:b]):
                out[a] = "; non-planar: nothing printed in this layer (" + out[a].strip("; ") + ")"
                self.bump("layers_left_empty")

    def _record_planar(self, k: int, a: Ann) -> None:
        """Planar material (other objects, the prime tower...): travels over field objects plan over it."""
        mv = self.mv
        s, e = mv.start[k], mv.end[k]
        if abs(e[0] - s[0]) < 1e-9 and abs(e[1] - s[1]) < 1e-9:
            return
        if mv.arc[k]:
            ap = move_points(int(mv.arc[k]), mv.ij[k], s, e, 1.0)
            self.raised.add(ap[:, 0], ap[:, 1], e[2])
        else:
            self.raised.add(np.array([s[0], e[0]]), np.array([s[1], e[1]]), e[2])
            ap = move_points(0, mv.ij[k], s, e, 0.5) if self.printed is not None else None
        if self.printed is not None:
            self.record(a.layer, ap[:, 0], ap[:, 1], e[2], False)

    def record(self, layer: int, x, y, z, support: bool) -> None:
        """What was printed, per layer (for support printed in the air)."""
        if self.printed is not None:
            x = np.asarray(x, dtype=float).ravel()
            self.printed.append((layer, x, np.asarray(y, dtype=float).ravel(),
                                 np.broadcast_to(np.asarray(z, dtype=float), x.shape), support))

    def _emit(self, out: list[str], lines: list[str], fix: bool = True, track: bool = True,
              original: str | None = None) -> None:
        """Append ``lines``. Orca writes a path's speed once; after a line we
        inserted changed the feed, the next move standing for one of Orca's
        gets Orca's feed back (``fix``). Every Z we wrote is recorded for the
        bed and height checks (``track``; Orca's own ``original`` line is not)."""
        orig_code = original.partition(";")[0].strip() if original is not None else None
        for ln in lines:
            code, sep, comment = ln.partition(";")
            cs = code.strip()
            head = cs.split(None, 1)[0].upper() if cs else ""
            if head in ("G0", "G1", "G2", "G3"):
                fm = _F_WORD.search(code)
                if fm:
                    self.out_f = float(fm.group(1))
                elif fix and self.want_f is not None and self.out_f != self.want_f and _XY_WORD.search(code):
                    ln = f"{code.rstrip()} F{fmt(self.want_f, 0)}" + ((" ;" + comment) if sep else "")
                    self.out_f = self.want_f
                if track and ln is not original and cs != orig_code and head in ("G0", "G1"):
                    m = _Z_WORD.search(code)
                    if m:
                        zv = float(m.group(1))
                        floor = self.s.z_offset + self.BED_FLOOR
                        if zv < floor - 1e-6:  # under the bed: put it on the floor, count it
                            self.bump("moves_raised_to_bed")
                            self.worst_dip = max(self.worst_dip, floor - zv)
                            ln = ln[:m.start(1)] + fmt(floor) + ln[m.end(1):]
                            zv = floor
                        self.max_z_written = max(self.max_z_written, zv)
                        self.min_z_written = min(self.min_z_written, zv)
            out.append(ln)

    def _zmove(self, z: float, note: str = "") -> str:
        self.z_unknown = False
        return f"G1 Z{fmt(z)} {self.s.z_feed}" + (f" ; non-planar: {note}" if note else "")

    # ============================================================ plain moves
    #: commands with which the printer moves the nozzle on its own: pauses, filament changes, macro calls
    _HEAD_MOVING_M = {"M0", "M1", "M25", "M125", "M226", "M600", "M601", "M98", "M701", "M702"}
    #: Klipper commands that move nothing
    _QUIET = ("SET_", "EXCLUDE_OBJECT", "RESPOND", "SAVE_GCODE_STATE", "UPDATE_DELAYED_GCODE", "M117", "M118")

    def _moves_head(self, head: str) -> bool:
        """A command after which the nozzle may not be where it was, by a path the plugin can't see: a pause,
        a filament change of the printer's, a macro (a word that is no G/M/T code)."""
        if head in self._HEAD_MOVING_M:
            return True
        if re.match(r"^[GMTDSFNXYZEIJKPR][-+]?\d", head) or head.startswith(self._QUIET):
            return False
        return bool(re.match(r"^[A-Z_][A-Z0-9_]+$", head))

    def _over_everything(self, note: str) -> list[str]:
        """Up over everything printed so far (and the travel lift), where the nozzle is."""
        st = self.st
        self.raised._flush()
        if self.raised.h is None:
            return []
        top = float(np.max(self.raised.h))
        if not math.isfinite(top) or top + self.s.travel_lift <= st.z + 1e-6:
            return []
        st.real_z = top + self.s.travel_lift
        self.bump("lifts_before_printer_commands")
        return [self._zmove(st.real_z, note)]

    def _lift_after_printer_move(self, line: str, w: dict) -> list[str]:
        """Orca's Z line after the printer moved the nozzle itself (G39 & co.; the nozzle is already
        where Orca's line says, as far as Orca knows): it runs, but never lower than the nozzle was
        before (Bambu's G39.3 checks the nozzle in place, and Orca's lift after it is its flat layer's
        height + 0.4, under a tilted part's top: 7 mm into the owner's L)."""
        st = self.st
        self.z_unknown = False
        st.real_z = None
        floor, self.z_floor = self.z_floor, None
        if floor is not None and floor > w["Z"] + 1e-6:
            st.real_z = floor
            self.bump("printer_check_lifts_raised")
            return [self._zmove(floor, f"not below where the nozzle was before the printer's check (Orca: "
                                       f"{line.split(';', 1)[0].strip()})")]
        return [line]

    def _plain(self, k: int, line: str) -> list[str]:
        """A planar move: untouched, unless the nozzle was left at a height Orca
        doesn't know (after a field object or an insertion)."""
        st, s, mv = self.st, self.s, self.mv
        w, tgt, de = mv.words[k], mv.end[k], float(mv.de[k])
        if self.z_unknown and "Z" in w and "E" not in w and "X" not in w and "Y" not in w:
            st.moved(tgt, w)
            return self._lift_after_printer_move(line, w)
        line = st.shift_e_word(line, w)
        # only a line that names X or Y moves sideways (after a block the printer may have skipped,
        # Orca's idea of where the nozzle is and ours differ: a Z-only line is still Z only)
        has_xy = ("X" in w or "Y" in w) and (abs(tgt[0] - st.x) > 1e-9 or abs(tgt[1] - st.y) > 1e-9)
        if st.real_z is None:
            lifted = self._over_obstacles(tgt, w, line, has_xy, de) or self._over_raised(tgt, w, line, has_xy, de)
            if lifted is not None:
                return lifted
            st.moved(tgt, w)
            return [line]
        if has_xy and de < 0:  # a wipe (Bambu writes it after the next object's label): stay above
            up = max(st.real_z, tgt[2])
            need = self.raised.max_along(st.x, st.y, tgt[0], tgt[1])
            if need is not None:
                up = max(up, need + 0.05)
            out = [self._zmove(up)] if up > st.real_z + 1e-6 else []
            out.append(strip_z(line))
            st.moved(tgt, w)
            st.real_z = up
            return out
        if has_xy and de <= 0:  # a travel: finish it up high, then land
            up = max(st.real_z, tgt[2])
            need = self.raised.max_along(st.x, st.y, tgt[0], tgt[1])
            if need is not None and need + 0.05 > up:
                up = need + s.travel_lift
            run = math.hypot(tgt[0] - st.x, tgt[1] - st.y)
            out = [self._zmove(up)] if up > st.real_z + 1e-6 else []
            out.append(strip_z(line))
            st.moved(tgt, w)
            near = self.raised.max_along(tgt[0], tgt[1], tgt[0], tgt[1])
            if near is not None and near > tgt[2] + 0.1:
                # printed higher right here (a tilted layer): no landing beside it, the next move sets the height
                st.real_z = up
                self.bump("landings_kept_up")
                return out
            out.append(self._zmove(tgt[2], "back to layer height"))
            st.real_z = None
            if up > tgt[2] + 0.3:  # off the layer: the ooze would hang (R41, R51)
                return self._retracted_travel(out, run)
            return out
        if not has_xy and "Z" in w and "E" not in w:
            st.moved(tgt, w)
            if tgt[2] >= st.real_z - 1e-6:
                st.real_z = None
                return [line]
            return [f"; non-planar: deferred {line.strip()}"]
        out = []
        if de > 0 and has_xy:
            if abs(st.real_z - tgt[2]) > 1.0:
                self.warnings.append("extrusion started right after a non-planar object without a travel")
            out.append(f"G1 Z{fmt(tgt[2])} ; non-planar: restore height")
            st.real_z = None
        st.moved(tgt, w)
        out.append(line)
        return out

    def obstacle_height(self, x0, y0, x1, y1, z_now: float) -> float | None:
        """Safe height for a straight move crossing finished curved bottoms."""
        if not self.obstacles:
            return None
        lift = self.s.travel_lift
        seg = shapely.LineString([(x0, y0), (x1, y1)]) if (x0, y0) != (x1, y1) else shapely.Point(x0, y0)
        need = None
        for foot, ztop in self.obstacles:
            if ztop + lift > z_now + 1e-6 and foot.intersects(seg):
                need = ztop + lift if need is None else max(need, ztop + lift)
        return need

    def _over_raised(self, tgt, w, line, has_xy, de) -> list[str] | None:
        """A planar travel or wipe crossing material printed higher: over it."""
        st = self.st
        if not has_xy or de > 0 or self.raised.h is None and not self.raised._lazy:
            return None
        need = self.raised.max_along(st.x, st.y, tgt[0], tgt[1])
        if need is None or need <= min(st.cmd_z, tgt[2]) + 0.05:
            return None
        self.bump("travels_over_raised")
        run = math.hypot(tgt[0] - st.x, tgt[1] - st.y)
        st.moved(tgt, w)
        if de < 0:  # a wipe: just above what it wipes over; the next travel lands
            st.real_z = need + 0.05
            return [self._zmove(need + 0.05, "over raised material"), strip_z(line)]
        return self._retracted_travel(
            [self._zmove(need + self.s.travel_lift, "over raised material"), strip_z(line), self._zmove(tgt[2])], run)

    def _over_obstacles(self, tgt, w, line, has_xy, de) -> list[str] | None:
        st = self.st
        if not has_xy or de > 0 or not self.obstacles:
            return None
        self.obstacles = [ob for ob in self.obstacles if ob[1] + self.s.travel_lift > st.cmd_z - 1e-6]
        safe = self.obstacle_height(st.x, st.y, tgt[0], tgt[1], max(st.cmd_z, tgt[2]))
        if safe is None:
            return None
        run = math.hypot(tgt[0] - st.x, tgt[1] - st.y)
        st.moved(tgt, w)
        self.bump("travels_lifted")
        # off the layer the ooze hangs in the air (Orca would have dragged it over the infill): retracted
        return self._retracted_travel([self._zmove(safe, "over curved bottom"), strip_z(line), self._zmove(tgt[2])], run)

    # ============================================================ field moves
    def _next_start_z(self, o: ObjectTransform) -> float | None:
        """Real height where the next extrusion starts, when it is the same
        object's, not support, and primed right where the nozzle is."""
        if self.skip_from is not None:  # the nozzle isn't where Orca thinks: it travels there first
            return None
        j = bisect.bisect_right(self.extrusions, self.k)
        if j >= len(self.extrusions):
            return None
        kk = int(self.extrusions[j])
        a = self.ann[int(self.mv.line[kk])]
        m = self.pre.get(kk)
        if self.tf(a.obj) is not o or a.support or m is None:
            return None
        if math.hypot(float(m.pts[0, 0]) - self.st.x, float(m.pts[0, 1]) - self.st.y) > 0.05:
            return None
        return float(m.z[0])

    def _back_from_block(self) -> list[str]:
        """At the end of a block the printer runs only if a flag is set (Bambu's timelapse and
        clog check: M622 J.. / M623): if it ran and moved the nozzle, back to where it was before
        it, over everything printed, so the nozzle is in the same place whether it ran or not.
        Without this, with timelapse off, the next move started from the parking spot the
        printer never went to: down into the part and through it."""
        st, s = self.st, self.s
        sx, sy, scmd, sreal = self.cond_from
        self.cond_from = None
        z_was = sreal if sreal is not None else scmd
        z_now = st.z
        if math.hypot(st.x - sx, st.y - sy) < 1e-6 and abs(z_now - z_was) < 1e-6:
            return []
        out = []
        if math.hypot(st.x - sx, st.y - sy) >= 1e-6:
            safe = max(z_now, z_was)
            need = self.raised.max_along(st.x, st.y, sx, sy)
            if need is not None:
                safe = max(safe, need + s.travel_lift)
            if safe > z_now + 1e-6:
                out.append(self._zmove(safe, "the block's end: back over the print"))
            out.append(f"G1 X{fmt(sx)} Y{fmt(sy)} F{fmt(s.travel_speed * 60, 0)} ; non-planar: back to before the block")
            z_now = safe
        if abs(z_now - z_was) > 1e-6:
            out.append(self._zmove(z_was, "back to the height before the block"))
        st.x, st.y, st.cmd_z, st.real_z = sx, sy, scmd, sreal
        self.bump("conditional_blocks_closed")
        return out

    def _moves_xy(self, k: int) -> bool:
        s, e = self.mv.start[k], self.mv.end[k]
        return abs(e[0] - s[0]) > 1e-9 or abs(e[1] - s[1]) > 1e-9

    def _leads_to_support(self, k: int) -> bool:
        """The next move that goes somewhere after travel ``k`` is support (of an object whose
        support prints elsewhere)."""
        mv = self.mv
        for kk in range(k + 1, min(k + 40, len(mv.de))):
            if not self._moves_xy(kk):
                continue
            a = self.ann[int(mv.line[kk])]
            return bool(a.support and mv.de[kk] > 0)
        return False

    def _skip(self, k: int, de: float, key: str = "support_moves_resliced") -> list[str]:
        """Orca's support line, travel or wipe where the support prints elsewhere
        (supports.interleave): the nozzle doesn't go there; its retraction stays."""
        st = self.st
        out = []
        if de > 0:
            st.emit_e(0.0, de)  # Orca's E moves on, ours doesn't
            self.bump(key)
        elif de < 0:  # a wipe: keep the retraction it does
            out.append(rebuild("G1", e_word=st.emit_e(de, de), feed=1800.0))
        if self.skip_from is None:
            self.skip_from = (st.x, st.y)
        st.moved(self.mv.end[k])
        return out

    def _resume(self) -> list[str]:
        """After skipped support: one straight travel, over everything printed,
        to where Orca's next move starts (not along the support's lines)."""
        sk, self.skip_from = self.skip_from, None
        st, s = self.st, self.s
        if sk is None or math.hypot(st.x - sk[0], st.y - sk[1]) < 1e-6:
            return []
        cur = st.real_z if st.real_z is not None else st.cmd_z
        safe = cur
        need = self.raised.max_along(sk[0], sk[1], st.x, st.y)
        if need is not None:
            safe = max(safe, need + s.travel_lift)
        out = [self._zmove(safe)] if safe > cur + 1e-6 else []
        st.real_z = safe if st.real_z is not None or safe > st.cmd_z + 1e-6 else None
        out.append(rebuild("G1", st.x, st.y, feed=s.travel_speed * 60.0))
        self.bump("support_travels_skipped")
        return self._retracted_travel(out, math.hypot(st.x - sk[0], st.y - sk[1]))

    def _field(self, k: int, o: ObjectTransform, off, line: str, a: Ann) -> list[str]:
        st, mv = self.st, self.mv
        w, tgt, de = mv.words[k], mv.end[k], float(mv.de[k])
        m = self.pre.get(k)
        if m is not None and a.support and o.support_interleave:
            return self._skip(k, de)
        if m is not None and self.skip_from is not None and de < 0:  # the wipe after left-out support
            return self._skip(k, de)
        if m is not None and de == 0 and o.support_interleave and self._leads_to_support(k):
            return self._skip(k, de)  # a travel to support printed elsewhere: the nozzle stays
        if m is not None and self.skip_from is not None:
            if de == 0:  # a travel: straight from where the nozzle really is
                start, self.skip_from = self.skip_from, None
                return self._field_travel(k, o, off, m, a, start=start)
            return self._resume() + self._field(k, o, off, line, a)
        if m is None:  # no XY change
            if "Z" in w and "E" not in w:
                st.moved(tgt, w)
                if self.z_unknown:  # after G39 & co. the nozzle may be on the plate: this lift must run
                    return self._lift_after_printer_move(line, w)
                return [f"; non-planar: {line.strip()} (height managed)"]
            if "E" in w:
                out = []
                if de > 0 and st.real_z is not None:  # a prime after a lifted travel: go down first
                    z0 = self._next_start_z(o)
                    if z0 is not None and z0 < st.real_z - 1e-4:
                        out.append(self._zmove(z0))
                        st.real_z = z0
                e_word = st.emit_e(de, de)
                st.moved(tgt)
                return out + [rebuild("G1", e_word=e_word, feed=w.get("F"))]
            st.moved(tgt, w)
            return [line]
        if de > 0:
            return self._field_extrusion(k, o, off, m, a)
        if de < 0:
            return self._field_wipe(k, o, m)
        return self._field_travel(k, o, off, m, a)

    def _field_extrusion(self, k, o, off, m: Mapped, a: Ann) -> list[str]:
        st, s, mv = self.st, self.s, self.mv
        w, tgt, de = mv.words[k], mv.end[k], float(mv.de[k])
        pts, z = m.pts, m.z
        feed = w.get("F")
        drop, key = None, None
        if m.ins is not None:  # support: pieces inside the part, holding nothing up, or in a gap are left out
            drop = self.planned_drop(k)
            key = "support_moves_dropped" if (m.ins | m.bad).any() else "support_moves_unneeded"
            if o.support_reslice and m.bad.any() and not m.ins.any():
                key = "support_moves_resliced"  # above a cut plane: printed again in the tilted layers
            if drop is not None and drop.all():  # left out whole: the nozzle doesn't go along it
                return self._skip(k, de, key)
        out: list[str] = []
        if drop is not None:
            z_safe = float(np.max(below_top(z, o))) + s.travel_lift
            need = self.raised.max_along(float(pts[0, 0]), float(pts[0, 1]), float(pts[-1, 0]), float(pts[-1, 1]))
            if need is not None:
                z_safe = max(z_safe, need + s.travel_lift)
            if st.real_z is not None:
                z_safe = max(z_safe, st.real_z)
        lifted = bool(drop is not None and drop[0])
        if lifted:
            if st.real_z is None or st.real_z < z_safe - 1e-6:
                out.append(self._zmove(z_safe))
                st.real_z = z_safe
        elif st.real_z is None or abs(st.real_z - z[0]) > 1e-4:
            z0 = hold(st.real_z, float(z[0]), s.z_hold)
            if st.real_z is None or z0 != st.real_z:
                out.append(self._zmove(z0))
            st.real_z = z0
        curz = st.real_z if st.real_z is not None else float(z[0])
        seg_xy = m.seg if m.seg is not None else np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        fl = m.fl
        if a.height > 0 and a.width > 0:
            fl = bead_ratio(fl, a.height, a.width)  # a thicker bead holds less than pro rata
        # volume per XY area is what a layer-space bead stands for: E follows the XY length
        share = seg_xy / max(seg_xy.sum(), 1e-12)
        des, orca_des = de * share * fl, de * share
        keep = [0, 1] if len(z) == 2 else simplify(np.column_stack([pts[:, 0], pts[:, 1], z]), fl, tol=s.z_tolerance)
        if drop is not None:  # split where the line enters or leaves a left-out stretch
            edges = np.nonzero(drop[1:] != drop[:-1])[0]
            keep = sorted(set(keep) | set(edges.tolist()) | set((edges + 1).tolist()))
            self.bump(key)
        first = True
        for a_i, b_i in zip(keep[:-1], keep[1:]):
            if drop is not None and drop[a_i:b_i + 1].any():
                st.emit_e(0.0, float(orca_des[a_i:b_i].sum()))  # left out: over it, without plastic
                if not lifted:
                    out.append(self._zmove(z_safe))
                    lifted = True
                out.append(rebuild("G1", pts[b_i, 0], pts[b_i, 1], feed=feed if first else None))
            else:
                if lifted:
                    out.append(self._zmove(float(z[a_i])))
                    lifted, curz = False, float(z[a_i])
                e_mm = float(des[a_i:b_i].sum())
                e_word = st.emit_e(e_mm, float(orca_des[a_i:b_i].sum()))
                curz = hold(curz, float(z[b_i]), s.z_hold)
                feed_k = feed if first else None
                if s.max_volumetric > 0 and self.want_f and e_mm > 0:
                    # thicker than Orca sliced it: more plastic per mm at Orca's speed; keep the
                    # filament's volumetric limit, in 5 % steps of Orca's speed
                    L3 = math.hypot(float(seg_xy[a_i:b_i].sum()), float(z[b_i] - z[a_i]))
                    cap = s.max_volumetric * 60.0 * L3 / (e_mm * s.filament_area)
                    if cap < 0.97 * self.want_f:
                        step = 0.05 * self.want_f
                        feed_k = max(math.floor(cap / step) * step, 300.0)
                        self.bump("flow_limited_moves")
                out.append(rebuild("G1", pts[b_i, 0], pts[b_i, 1], curz, e_word, feed_k))
            first = False
        st.real_z = z_safe if lifted else curz
        st.moved(tgt)
        if drop is None:
            self.raised.add(pts[:, 0], pts[:, 1], z)
            self.record(a.layer, pts[:, 0], pts[:, 1], z, a.support)
        elif not drop.all():
            printed = ~drop
            self.raised.add(pts[printed, 0], pts[printed, 1], z[printed])
            self.record(a.layer, pts[printed, 0], pts[printed, 1], z[printed], a.support)
        self.bump("moves_remapped")
        return out

    def _field_wipe(self, k, o, m: Mapped) -> list[str]:
        """A wipe while retracting: follow the surface, never dig in, never below
        the nozzle (a wipe Bambu writes after the next object's label can lie far
        from that object, where its surface extended sideways is under the bed)
        and not up to Orca's layer-space height either."""
        st, mv = self.st, self.mv
        w, tgt, de = mv.words[k], mv.end[k], float(mv.de[k])
        pts, zc = m.pts, below_top(m.z, o)
        if st.real_z is None:
            st.real_z = float(mv.start[k][2])
        out, n = [], len(pts) - 1
        for i in range(1, len(pts)):
            zz = max(float(zc[i]), st.real_z)
            need = self.raised.max_along(float(pts[i - 1, 0]), float(pts[i - 1, 1]), float(pts[i, 0]), float(pts[i, 1]))
            if need is not None:
                zz = max(zz, need + 0.05)
            out.append(rebuild("G1", pts[i, 0], pts[i, 1], zz, st.emit_e(de / n, de / n), w.get("F") if i == 1 else None))
            st.real_z = zz
        st.moved(tgt)
        return out

    def _field_travel(self, k, o, off, m: Mapped, a: Ann, w: dict | None = None, start=None) -> list[str]:
        """A travel: over the layer surface and everything printed, from the
        nozzle's height (not up to Orca's layer-space height: at the low end of
        a 45 deg layer that is 15 mm up and down for a 0.45 mm hop). One Orca
        didn't retract for, short and with nothing taller on the way, follows
        the layer surface in one move."""
        st, s, mv = self.st, self.s, self.mv
        w = mv.words[k] if w is None else w
        skipped = start is not None  # from where the nozzle really is (support left out before it): no skimming
        start, tgt = (mv.start[k] if start is None else (float(start[0]), float(start[1]))), mv.end[k]
        feed = w.get("F")
        zc = below_top(m.z, o)
        safe = float(np.max(zc)) + s.travel_lift
        need, under = self.raised.max_along_both(start[0], start[1], tgt[0], tgt[1])
        cur = st.real_z if st.real_z is not None else float(start[2])
        # the map is read 3 x 3 cells around the path: on a tilted layer that takes in lines of this
        # layer printed uphill, higher by up to that much x the slope but not in the nozzle's way
        tol = s.skim_tol + min(1.25 * o.layer_slope, 1.0)
        run = float(np.hypot(tgt[0] - start[0], tgt[1] - start[1]))
        if (s.skim_travels and not skipped and not st.retracted and run <= s.skim_max_len and o.layer_slope <= s.skim_max_slope
                and abs(float(zc[-1]) - cur) <= s.skim_max_dz):
            sx, sy, sz = m.pts[:, 0], m.pts[:, 1], zc
            if (float(sz.min()) >= s.z_offset + self.BED_FLOOR
                    and (need is None or need <= max(float(np.max(sz)), cur) + tol)
                    and self.clear_underneath(sz, cur, o, under)):
                keep = simplify(np.column_stack([sx, sy, sz]), np.ones(len(sx) - 1), tol=s.z_tolerance)
                out = []
                for i in keep[1:]:
                    zk = hold(cur, float(sz[i]), s.z_hold)
                    out.append(rebuild("G1", sx[i], sy[i], zk, feed=feed if not out else None))
                    cur = zk
                st.real_z = cur
                self.bump("travels_skimmed")
                st.moved(tgt)
                return out
        if need is not None:
            safe = max(safe, need + s.travel_lift)
        out = []
        if cur < safe - 1e-6:
            out.append(self._zmove(safe))
            cur = safe
        st.real_z = cur
        out.append(rebuild("G1", tgt[0], tgt[1], feed=feed))
        self.bump("travels_lifted")
        st.moved(tgt)
        # off the surface the ooze hangs in the air (Orca drags such a travel over the infill, which wipes it)
        return self._retracted_travel(out, run)

    def clear_underneath(self, zc, cur: float, o: ObjectTransform, under: float | None) -> bool:
        """A skimmed travel runs from the nozzle's height to the surface at its
        end, so its lowest point is the lower of the two: material on the cells
        the path crosses (``under``) must not be higher than that, but for the
        uphill line of the same layer, which a steep surface puts up to half a
        cell higher."""
        low = min(cur, float(zc[-1]), float(np.min(zc)))
        return under is None or under <= low + self.s.skim_tol + min(0.5 * o.layer_slope, 0.5)

    # ============================================================ insertions
    def _insert_after(self, out: list[str], a: Ann, last: bool = True, tool: int | None = None) -> None:
        """At the end of an object's section in a layer: the insertions for that section's filament; at
        its last section, all that's left (curved shells, support of a filament with no section here)."""
        o = self.tf(a.obj)
        if o is None:
            return
        copy, key = a.obj[2], round(a.layer_z, 3)
        off = o.offsets.get(copy)
        if last and o.obstacles_after_z and off is not None:
            for foot, ztop in o.obstacles_after_z.get(key, []):
                self.obstacles.append((shapely.affinity.translate(foot, off[0], off[1]), ztop + o.z_shift))
        shells = o.shells_after_z.get(key) if o.shells_after_z else None
        if shells:
            mark = (a.obj, key)
            shells = [sh for sh in shells if (mark, id(sh)) not in self._emitted_shells
                      and (last or (sh.tool is not None and sh.tool == tool))]
            for sh in shells:
                self._emitted_shells.add((mark, id(sh)))
        if shells:
            if off is None:
                self.warnings.append(f"object {o.name!r} copy {copy}: no placement found, curved tops skipped")
            else:
                self._insert_shells(out, shells, off, a.layer_z + self.s.z_offset, o.z_shift, a.layer, tool)

    def _insert_shells(self, out, shells, off, lz: float, z_shift: float, layer: int, tool) -> None:
        """The shells in order; a run of support in another filament than the one loaded
        (``tool``) is wrapped in a copy of Orca's filament change there and back."""
        st, s = self.st, self.s
        expected = (st.x, st.y)  # where Orca's next move expects the nozzle
        if self.skip_from is not None:  # Orca's support was skipped: the nozzle is still where it was
            st.x, st.y = self.skip_from
            self.skip_from = None
        runs: list = []
        for sh in shells:
            t = sh.tool if sh.tool is not None and tool is not None and sh.tool != tool else None
            if runs and runs[-1][0] == t:
                runs[-1][1].append(sh)
            else:
                runs.append((t, [sh]))
        pulled = 0.0  # the filament is pulled back this far by a copied change (its own retraction)
        for t, group in runs:
            to = back = None
            if t is not None:
                tz = self._tower_heights(t, tool) if self._change(t, tool) is not None else None
                to = self._change(t, tool, tower_z=tz[0] if tz else None)
                back = self._change(tool, t, tower_z=tz[1] if tz else None)
            if to is None or back is None:
                if t is not None:  # no change of Orca's to copy: the filament loaded
                    self.bump("support_pieces_other_filament_two_nozzles" if getattr(self, "two_nozzles", False)
                              else "support_pieces_other_filament", len(group))
                self._emit(out, self._shells(group, off, lz, z_shift, layer, pulled=pulled), fix=False)
                pulled = 0.0
                continue
            if pulled <= 0 and (s.retract_length > 0):
                out.append(self._retract())  # as Orca does before its own change
            self._emit(out, to[0], fix=False, track=False)
            st.x, st.y, st.real_z = to[1]
            s.use_tool(t)
            self._emit(out, self._shells(group, off, lz, z_shift, layer, back=False, pulled=to[2]), fix=False)
            self._emit(out, back[0], fix=False, track=False)
            st.x, st.y, st.real_z = back[1]
            s.use_tool(tool)
            pulled = back[2]
            self.bump("filament_changes_added", 2)
            if tz:
                self.tower_top = max(self.tower_top, *tz)
                self.bump("tower_layers_added", 1 if tz[0] == tz[1] else 2)
            else:
                self.bump("filament_purged_mm", round(self._purge_of(t, tool) + self._purge_of(tool, t)))
            if self._fan is not None:
                out.append(self._fan + " ; non-planar: the fan as before the change")
        if pulled > 0 or runs and runs[-1][0] is not None and self._change(runs[-1][0], tool) is not None:
            # after a change: over everything to where Orca's next move starts, the filament as Orca left it
            ex, ey = expected
            safe = self._safe_to(ex, ey, st.z)
            if safe > st.z + 1e-6:
                out.append(self._zmove(safe))
            out.append(f"G1 X{fmt(ex)} Y{fmt(ey)} F{fmt(s.travel_speed * 60, 0)}")
            prime = pulled - (s.retract_length if st.retracted else 0.0)
            if prime > 1e-6:  # where Orca prints next, not here over the part (it would drip on it)
                out.append(f"{self._PUSH}{fmt(prime, 5)} mm")
            st.x, st.y, st.real_z = ex, ey, max(safe, st.z)
        elif (st.x, st.y) != expected:  # Orca's next move expects its own position: a travel takes it there
            self.skip_from, (st.x, st.y) = (st.x, st.y), expected

    def _retract(self) -> str:
        if self.s.firmware_retract:
            return "G10 ; non-planar: retract"
        return f"G1 {self.st.emit_e(-self.s.retract_length, 0.0)} F{fmt(self.s.retract_speed * 60, 0)}"

    def _unretract(self) -> str:
        if self.s.firmware_retract:
            return "G11 ; non-planar: unretract"
        return f"G1 {self.st.emit_e(self.s.retract_length, 0.0)} F{fmt(self.s.deretract_speed * 60, 0)}"

    def _safe_to(self, x, y, base: float) -> float:
        """Height to travel from the nozzle to (x, y) at: over curved bottoms and printed material."""
        st, s = self.st, self.s
        safe = base
        over = self.obstacle_height(st.x, st.y, x, y, safe)
        if over is not None:
            safe = max(safe, over)
        need = self.raised.max_along(st.x, st.y, x, y)
        if need is not None:
            safe = max(safe, need + s.travel_lift)
        return safe

    def _shells(self, shells, off, layer_z: float, z_shift: float, layer: int, back: bool = True,
                pulled: float = 0.0) -> list[str]:
        """Print ``shells`` (curved top shells or support the plugin prints itself) from the nozzle's
        place; back there at the end (``back``). ``pulled``: the filament starts pulled back this far
        (a filament change's own retraction), pushed back at the first path."""
        st, s = self.st, self.s
        sup_only = all(sh.is_support for sh in shells)
        out = ["; non-planar: support the plugin prints itself (re-sliced trees or a column)" if sup_only else
               f"; non-planar: {sum(1 for sh in shells if not sh.is_support)} curved top shell(s)"]
        x0, y0 = st.x, st.y
        cur_z = st.z
        txy = f"F{fmt(s.travel_speed * 60, 0)}"
        can_retract = s.retract_length > 0 or s.firmware_retract
        for shell in shells:
            if not shell.is_support and shell.index != 0 and any(len(p.points) > 1 for p in shell.paths):
                # its own layer in Orca's preview: Orca starts a layer only at its layer-change tag, so
                # stacked shells filed under one layer vanished together on one slider step (ironing
                # stays with its top shell; a tag is never left without moves after it)
                top, h = fmt(shell.max_z + z_shift), fmt(shell.thickness)
                out += (["; CHANGE_LAYER", f"; Z_HEIGHT: {top}", f"; LAYER_HEIGHT: {h}"] if self._bambu_layer_tags() else
                        [";LAYER_CHANGE", f";Z:{top}", f";HEIGHT:{h}"])
            if shell.kind:
                out.append(f"; non-planar: {shell.kind}")
            out += ([f"; FEATURE: {shell.role}", f"; LINE_WIDTH: {fmt(shell.width)}",
                     f"; LAYER_HEIGHT: {fmt(shell.thickness)}"] if s.bbl_tags else
                    [f";TYPE:{shell.role}", f";WIDTH:{fmt(shell.width)}", f";HEIGHT:{fmt(shell.thickness)}"])
            speed = (shell.speed or (s.iron_speed if shell.role == "Ironing" else s.top_speed)) * 60.0
            if s.max_volumetric > 0 and shell.mm3_per_mm > 0:  # the loaded filament's flow limit, as Orca's own moves
                speed = min(speed, s.max_volumetric / shell.mm3_per_mm * 60.0)
            first_path = True
            for path in shell.paths:
                p = path.points.copy()
                if len(p) < 2:
                    continue
                p[:, 0] += off[0]
                p[:, 1] += off[1]
                p[:, 2] += z_shift
                d = math.hypot(p[0, 0] - st.x, p[0, 1] - st.y)
                moved = d > 0.05 or abs(cur_z - p[0, 2]) > 0.05
                direct = False
                if shell.is_support and not first_path and 0.05 < d <= 3.0 and abs(cur_z - p[0, 2]) <= 0.05:
                    # line to line inside a support column: straight across, as Orca does in its supports
                    need = self.raised.max_along(st.x, st.y, float(p[0, 0]), float(p[0, 1]))
                    direct = need is None or need <= cur_z + 0.05
                first_path = False
                if direct:
                    out.append(f"G1 X{fmt(p[0, 0])} Y{fmt(p[0, 1])} {txy}")
                elif moved:  # over what is between here and the path's start, not the whole shell's top
                    safe = self._safe_to(float(p[0, 0]), float(p[0, 1]), max(cur_z, float(p[0, 2])) + s.travel_lift)
                    retract = d > 1.0 and can_retract and pulled <= 0
                    if retract:
                        out.append(self._retract())
                    out += [self._zmove(safe), f"G1 X{fmt(p[0, 0])} Y{fmt(p[0, 1])} {txy}", self._zmove(float(p[0, 2]))]
                    if retract:
                        out.append(self._unretract())
                if pulled > 0:  # after a filament change: its retraction undone here, as Orca does at its tower
                    out.append(f"G1 {st.emit_e(pulled, 0.0)} F{fmt(s.deretract_speed * 60, 0)}")
                    pulled = 0.0
                # shells are vertical offsets of a surface: volume per XY area, E follows the XY length
                seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
                des = shell.mm3_per_mm * seg * path.flow * s.flow_ratio / s.filament_area
                keep = simplify(p, np.asarray(path.flow, dtype=float), tol=s.z_tolerance)
                zw = cur_z if direct or not moved else float(p[0, 2])
                for a_i, b_i in zip(keep[:-1], keep[1:]):
                    zw = hold(zw, float(p[b_i, 2]), s.z_hold)
                    out.append(rebuild("G1", p[b_i, 0], p[b_i, 1], zw, st.emit_e(float(des[a_i:b_i].sum()), 0.0),
                                       speed if a_i == 0 else None))
                self.raised.add(p[:, 0], p[:, 1], p[:, 2])
                self.record(layer, p[:, 0], p[:, 1], p[:, 2], shell.is_support)
                st.x, st.y = float(p[-1, 0]), float(p[-1, 1])
                cur_z = zw
            if not shell.is_support:
                self.bump("shells_inserted")
        if pulled > 0:  # nothing printed: the filament as it was
            out.append(f"G1 {st.emit_e(pulled, 0.0)} F{fmt(s.deretract_speed * 60, 0)}")
        if not back:  # a filament change follows: up from here, it travels on its own
            if can_retract:
                out.append(self._retract())
            safe = max(cur_z, layer_z, st.cmd_z) + s.travel_lift
            out.append(self._zmove(safe))
            st.real_z = safe
            out.append("; non-planar: end of support")
            return out
        # back above the starting point; the next travel restores Orca's height
        safe = self._safe_to(x0, y0, max(cur_z, layer_z, st.cmd_z) + s.travel_lift)
        if can_retract:
            out.append(self._retract())
        out += [self._zmove(safe), f"G1 X{fmt(x0)} Y{fmt(y0)} {txy}"]
        if can_retract:
            out.append(self._unretract())
        st.x, st.y, st.real_z = x0, y0, safe
        out.append("; non-planar: end of support" if sup_only else "; non-planar: end of curved top shells")
        return out

    # ================================================================ guards
    def _finish(self, out: list[str]) -> str:
        dips = self.stats.get("moves_raised_to_bed", 0)
        if dips:
            # a few moves a hair under the bed are raised to it; many, or far under, mean the
            # field is wrong there and so would the print be: don't write it
            if dips > max(20, 0.005 * self.stats.get("moves_remapped", 0)) or self.worst_dip > 0.5:
                raise ValueError(f"the non-planar toolpath would move the nozzle {self.worst_dip:.2f} mm under the bed "
                                 f"in {int(dips)} moves; nothing was written. This is a plugin bug: please report it "
                                 "with the 3MF")
            self.warnings.append(f"{int(dips)} moves would have gone under the bed (at most {self.worst_dip:.2f} mm); "
                                 "they were raised to it. Look at the first layers of the tilted parts in the preview")
        lim, what = self.s.max_print_height, "maximum print height"
        if lim <= 0 and self.s.printable_height > 0:  # Orca's z-hop may pass it by its lift; so may ours
            lim, what = self.s.printable_height + max(self.s.travel_lift, 0.0) + 0.5, "printer's height"
        if lim > 0 and self.max_z_written > lim + 1e-6:
            raise ValueError(f"the non-planar toolpath reaches Z {self.max_z_written:.2f} mm, above the {what} of "
                             f"{lim:.2f} mm; lower the part, the angle or the travel lift")
        if self.printed:
            mm, z_air = supports.in_air(self.printed, self.s.z_offset)
            mm *= self.s.max_segment
            self.printed = None
            if mm >= supports.AIR_WARN:
                self.stats["support_in_air_mm"] = mm
                self.warnings.append(f"about {mm:.0f} mm of support prints with nothing under it (the lowest at Z "
                                     f"{z_air:.1f} mm): look at the supports in the preview")
        if self.stats.get("support_moves_dropped") or self.stats.get("support_moves_unneeded"):
            out, n = drop_idle_primes(out, self.s.relative_e)
            if n:
                self.stats["idle_primes_removed"] = n
        return "\n".join(out) + "\n"

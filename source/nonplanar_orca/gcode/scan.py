"""One pass over Orca's G-code: annotations per line and a table of moves.

Both comment dialects Orca writes are understood (``;LAYER_CHANGE`` /
``;Z:`` / ``;TYPE:`` / ``;HEIGHT:`` / ``;WIDTH:`` and the Bambu style
``; CHANGE_LAYER`` / ``; Z_HEIGHT:`` / ``; FEATURE:`` / ``; LAYER_HEIGHT:`` /
``; LINE_WIDTH:``), and Orca's object labels
``; printing object NAME id:N copy K`` ... ``; stop printing object ...``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_WORD = re.compile(r"([A-Za-z])\s*(" + NUM + ")")
LABEL_START = re.compile(r"^;\s*printing object (.*) id:(\d+) copy (\d+)\s*$")
LABEL_STOP = re.compile(r"^;\s*stop printing object (.*) id:(\d+) copy (\d+)\s*$")
MOVES = ("G0", "G1", "G2", "G3")


def parse_words(code: str) -> dict[str, float]:
    return {k.upper(): float(v) for k, v in _WORD.findall(code)}


def fmt(v: float, digits: int = 3) -> str:
    s = f"{v:.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def rebuild(head: str, x=None, y=None, z=None, e_word: str | None = None, feed=None) -> str:
    parts = [head]
    if x is not None:
        parts.append(f"X{fmt(x)}")
    if y is not None:
        parts.append(f"Y{fmt(y)}")
    if z is not None:
        parts.append(f"Z{fmt(z)}")
    if e_word:
        parts.append(e_word)
    if feed is not None:
        parts.append(f"F{fmt(feed, 0)}")
    return " ".join(parts)


def strip_z(line: str) -> str:
    code, _, comment = line.partition(";")
    code = re.sub(r"\s*Z\s*" + NUM, "", code)
    return code.rstrip() + ((" ;" + comment) if comment else "")


@dataclass(slots=True)
class Ann:
    """What a line belongs to."""

    layer: int
    layer_z: float
    feature: str
    obj: tuple[str, int, int] | None  # (name, label id, copy)
    height: float
    width: float

    @property
    def support(self) -> bool:
        return self.feature.lower().startswith("support")


def annotate(lines: list[str]) -> list[Ann]:
    """One :class:`Ann` per line; a stop label still belongs to its block."""
    out = []
    layer, layer_z, feature, obj = -1, 0.0, "", None
    height, width = 0.2, 0.45
    for raw in lines:
        line = raw.strip()
        stop = False
        if line.startswith(";"):
            body = line[1:].strip()
            up = body.upper()
            try:
                if up in ("LAYER_CHANGE", "CHANGE_LAYER"):
                    layer += 1
                elif up.startswith(("Z:", "Z_HEIGHT:")):
                    prev, layer_z = layer_z, float(body.split(":", 1)[1])
                    # Orca writes ;HEIGHT: right after; without it the layer is the step from the last one
                    if 0.0 < layer_z - prev < 2.0:
                        height = layer_z - prev
                elif up.startswith(("TYPE:", "FEATURE:")):
                    feature = body.split(":", 1)[1].strip()
                elif up.startswith(("HEIGHT:", "LAYER_HEIGHT:")):
                    height = float(body.split(":", 1)[1])
                elif up.startswith(("WIDTH:", "LINE_WIDTH:")):
                    width = float(body.split(":", 1)[1])
                elif (m := LABEL_START.match(line)) is not None:
                    obj = (m.group(1), int(m.group(2)), int(m.group(3)))
                elif LABEL_STOP.match(line):
                    stop = True
            except ValueError:
                pass
        out.append(Ann(layer, layer_z, feature, obj, height, width))
        if stop:
            obj = None
    return out


def is_stop(line: str) -> bool:
    s = line.strip()
    return s.startswith(";") and LABEL_STOP.match(s) is not None


@dataclass
class Moves:
    """Every G0-G3 line in absolute coordinates (``n`` moves, arrays of length ``n``)."""

    line: np.ndarray  # line index
    arc: np.ndarray  # 0: G0/G1, 2: G2, 3: G3
    start: np.ndarray  # (n, 3) where the move starts (Orca's height)
    end: np.ndarray  # (n, 3)
    de: np.ndarray  # extrusion (E change), whatever the E mode
    ij: np.ndarray  # (n, 2) arc centre offsets (nan when absent)
    relative: np.ndarray  # True for a move in G91 mode (never rewritten)
    words: list  # the parsed words of each move

    def at_line(self) -> dict[int, int]:
        return {int(i): k for k, i in enumerate(self.line.tolist())}


def scan_moves(lines: list[str], relative_e: bool = True) -> Moves:
    """Parse every move once, following G90/G91, M82/M83 and G92."""
    idx, arc, st, en, des, ij, rel, words = [], [], [], [], [], [], [], []
    x = y = z = e = 0.0
    absolute, rel_e = True, relative_e
    for i, raw in enumerate(lines):
        code = raw.split(";", 1)[0].strip()
        if not code:
            continue
        head = code.split(None, 1)[0].upper()
        if head == "G90":
            absolute = True
        elif head == "G91":
            absolute = False
        elif head in ("M82", "M83"):
            rel_e = head == "M83"
        elif head == "G92":
            w = parse_words(code[3:])
            x, y, z, e = w.get("X", x), w.get("Y", y), w.get("Z", z), w.get("E", e)
        elif head in MOVES:
            w = parse_words(code[len(head):])
            if absolute:
                tgt = (w.get("X", x), w.get("Y", y), w.get("Z", z))
            else:
                tgt = (x + w.get("X", 0.0), y + w.get("Y", 0.0), z + w.get("Z", 0.0))
            de = 0.0
            if "E" in w:
                de = w["E"] if rel_e else w["E"] - e
                e = e + w["E"] if rel_e else w["E"]
            idx.append(i)
            arc.append(int(head[1]) if head in ("G2", "G3") else 0)
            st.append((x, y, z))
            en.append(tgt)
            des.append(de)
            ij.append((w.get("I", math.nan), w.get("J", math.nan)))
            rel.append(not absolute)
            words.append(w)
            x, y, z = tgt
    n = len(idx)
    return Moves(np.asarray(idx, dtype=np.int64), np.asarray(arc, dtype=np.int8),
                 np.asarray(st, dtype=float).reshape(n, 3), np.asarray(en, dtype=float).reshape(n, 3),
                 np.asarray(des, dtype=float), np.asarray(ij, dtype=float).reshape(n, 2),
                 np.asarray(rel, dtype=bool), words)


def move_points(arc: int, ij, start, end, max_seg: float) -> np.ndarray:
    """XY polyline of a move (arcs linearised), subdivided to ``max_seg``."""
    sx, sy, ex, ey = start[0], start[1], end[0], end[1]
    if arc and (math.isfinite(ij[0]) or math.isfinite(ij[1])):
        cx, cy = sx + (ij[0] if math.isfinite(ij[0]) else 0.0), sy + (ij[1] if math.isfinite(ij[1]) else 0.0)
        r = math.hypot(sx - cx, sy - cy)
        a0, a1 = math.atan2(sy - cy, sx - cx), math.atan2(ey - cy, ex - cx)
        if arc == 2:  # clockwise
            while a1 >= a0:
                a1 -= 2 * math.pi
        else:
            while a1 <= a0:
                a1 += 2 * math.pi
        n = max(2, int(math.ceil(abs(a1 - a0) * r / max_seg)) + 1)
        a = np.linspace(a0, a1, n)
        pts = np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)
        pts[-1] = (ex, ey)
        return pts
    n = max(2, int(math.ceil(math.hypot(ex - sx, ey - sy) / max_seg)) + 1)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return np.array([sx, sy]) + np.array([ex - sx, ey - sy]) * t


def moves_points(arc, ij, start, end, max_seg: float) -> tuple[np.ndarray, np.ndarray]:
    """:func:`move_points` of many moves at once: (the points stacked, how many per move). The same
    numbers as one by one (straight moves in one go, arcs one by one)."""
    n_mv = len(start)
    curved = (np.asarray(arc) != 0) & (np.isfinite(ij[:, 0]) | np.isfinite(ij[:, 1]))
    sx, sy, ex, ey = start[:, 0].tolist(), start[:, 1].tolist(), end[:, 0].tolist(), end[:, 1].tolist()
    counts, arcs = np.empty(n_mv, dtype=np.int64), {}
    for i in range(n_mv):
        if curved[i]:
            arcs[i] = move_points(int(arc[i]), ij[i], start[i], end[i], max_seg)
            counts[i] = len(arcs[i])
        else:
            counts[i] = max(2, int(math.ceil(math.hypot(ex[i] - sx[i], ey[i] - sy[i]) / max_seg)) + 1)
    first = np.cumsum(counts) - counts
    within = np.arange(int(counts.sum())) - np.repeat(first, counts)
    t = within * np.repeat(1.0 / (counts - 1), counts)  # np.linspace(0, 1, n) of each move
    t[first + counts - 1] = 1.0
    d = end[:, :2] - start[:, :2]
    P = np.repeat(start[:, :2], counts, axis=0) + np.repeat(d, counts, axis=0) * t[:, None]
    for i, pts in arcs.items():
        P[first[i]:first[i] + counts[i]] = pts
    return P, counts


def cumlen(pts: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))])

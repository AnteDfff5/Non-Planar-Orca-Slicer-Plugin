"""Motion helpers: the printed-height map, E bookkeeping, smoothing, bead area, idle primes."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .scan import NUM, fmt, parse_words

#: the cell and its 8 neighbours (row 4 is the cell itself)
NB_X = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1])
NB_Y = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1])


class RaisedMap:
    """The highest material printed so far, per XY cell of the plate.

    Orca plans travels and wipes from its own flat layer heights; material the
    plugin prints higher (tilted layers, curved shells, waves) is invisible to
    them. Every travel and wipe is checked against this map. Polylines are
    drawn in lazily, in batches, on the next query."""

    def __init__(self, res: float = 0.5, lo: float = -100.0, hi: float = 500.0):
        self.res, self.lo = res, lo
        self.n = int(math.ceil((hi - lo) / res))
        self.h = None
        self._lazy: list = []
        self._lazy_n = 0

    def add(self, x, y, z) -> None:
        """A printed polyline (G-code XY; ``z`` one height or one per point)."""
        x = np.asarray(x, dtype=float).ravel()
        if not len(x):
            return
        z = np.asarray(z, dtype=float)
        self._lazy.append((x, np.asarray(y, dtype=float).ravel(), z if z.shape == x.shape else np.broadcast_to(z, x.shape)))
        self._lazy_n += len(x)
        if self._lazy_n > 200000:
            self._flush()

    def _flush(self) -> None:
        if not self._lazy:
            return
        lazy, self._lazy, self._lazy_n = self._lazy, [], 0
        single = [q for q in lazy if len(q[0]) == 1]
        if single:
            self._draw(*(np.concatenate([q[k] for q in single]) for k in range(3)))
        multi = [q for q in lazy if len(q[0]) > 1]
        if not multi:
            return
        x, y, z = (np.concatenate([q[k] for q in multi]) for k in range(3))
        a = np.ones(len(x), dtype=bool)
        a[np.cumsum([len(q[0]) for q in multi]) - 1] = False  # every point but a polyline's last starts a segment
        a = np.nonzero(a)[0]
        x0, x1, y0, y1, z0, z1 = x[a], x[a + 1], y[a], y[a + 1], z[a], z[a + 1]
        k = np.maximum(1, np.ceil(np.hypot(x1 - x0, y1 - y0) / (0.5 * self.res)).astype(np.int64))
        seg = np.repeat(np.arange(len(k)), k + 1)
        t = (np.arange(len(seg)) - np.repeat(np.cumsum(k + 1) - (k + 1), k + 1)) / k[seg]
        self._draw(x0[seg] + (x1[seg] - x0[seg]) * t, y0[seg] + (y1[seg] - y0[seg]) * t, z0[seg] + (z1[seg] - z0[seg]) * t)

    def _draw(self, x, y, z) -> None:
        ix = np.floor((x - self.lo) / self.res).astype(np.int64)
        iy = np.floor((y - self.lo) / self.res).astype(np.int64)
        ok = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        if ok.any():
            if self.h is None:
                self.h = np.full((self.n, self.n), -np.inf, dtype=np.float32)
            np.maximum.at(self.h, (ix[ok], iy[ok]), z[ok].astype(np.float32))

    def max_along_both(self, x0: float, y0: float, x1: float, y1: float) -> tuple[float | None, float | None]:
        """The highest material within a cell of the straight path (about half a
        millimetre either side: the nozzle tip is about 1 mm across), and on the
        cells the path itself crosses. None where there is none."""
        self._flush()
        if self.h is None:
            return None, None
        n = max(2, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / (0.5 * self.res))) + 1)
        t = np.linspace(0.0, 1.0, n)
        ix = np.floor((x0 + (x1 - x0) * t - self.lo) / self.res).astype(np.int64)
        iy = np.floor((y0 + (y1 - y0) * t - self.lo) / self.res).astype(np.int64)
        if ix.max() + 2 <= 0 or iy.max() + 2 <= 0 or ix.min() - 1 >= self.n or iy.min() - 1 >= self.n:
            return None, None
        jx, jy = ix[None, :] + NB_X[:, None], iy[None, :] + NB_Y[:, None]
        ok = (jx >= 0) & (jx < self.n) & (jy >= 0) & (jy < self.n)
        v = np.where(ok, self.h[np.clip(jx, 0, self.n - 1), np.clip(jy, 0, self.n - 1)], -np.inf)
        wide, centre = float(v.max()), float(v[4].max())
        return (wide if np.isfinite(wide) else None), (centre if np.isfinite(centre) else None)

    def max_along(self, x0: float, y0: float, x1: float, y1: float) -> float | None:
        return self.max_along_both(x0, y0, x1, y1)[0]


@dataclass
class State:
    """Where the nozzle is, and the E bookkeeping."""

    x: float = 0.0
    y: float = 0.0
    cmd_z: float = 0.0  # the height Orca believes it is at
    real_z: float | None = None  # the nozzle's height when it differs
    e: float = 0.0  # Orca's E (absolute mode)
    e_shift: float = 0.0  # our absolute E minus Orca's
    e_carry: float = 0.0  # relative E rounding remainder
    absolute: bool = True
    relative_e: bool = True
    retracted: bool = False  # Orca retracted and hasn't primed again: its travel is lifted

    @property
    def z(self) -> float:
        return self.cmd_z if self.real_z is None else self.real_z

    def mode(self, head: str, w: dict) -> None:
        if head in ("G90", "G91"):
            self.absolute = head == "G90"
        elif head in ("M82", "M83"):
            self.relative_e = head == "M83"
        elif head == "G92":
            if "E" in w:
                self.e, self.e_shift = w["E"], 0.0
            self.x, self.y = w.get("X", self.x), w.get("Y", self.y)
            if "Z" in w:
                self.cmd_z, self.real_z = w["Z"], None

    def moved(self, end, w: dict | None = None) -> None:
        """Orca's move to ``end`` is done (its own E, when ``w`` is given)."""
        self.x, self.y, self.cmd_z = float(end[0]), float(end[1]), float(end[2])
        if w is not None and "E" in w:
            self.e = self.e + w["E"] if self.relative_e else w["E"]

    def emit_e(self, new_de: float, orca_de: float) -> str:
        """E word for extruding ``new_de`` where Orca's file extruded ``orca_de``."""
        if self.relative_e:
            self.e_carry += new_de  # the rounding remainder carries: long paths keep their total
            q = round(self.e_carry, 5)
            self.e_carry -= q
            return f"E{fmt(q, 5)}"
        self.e += orca_de
        self.e_shift += new_de - orca_de
        return f"E{fmt(self.e + self.e_shift, 5)}"

    def shift_e_word(self, line: str, w: dict) -> str:
        """Absolute E: an untouched line's E moves by what we added so far."""
        if self.relative_e or "E" not in w or abs(self.e_shift) < 1e-12:
            return line
        code, sep, comment = line.partition(";")
        return re.sub(r"E\s*" + NUM, f"E{fmt(w['E'] + self.e_shift, 5)}", code, count=1) + sep + comment


def hold(cur: float | None, z: float, band: float) -> float:
    """The height to write: ``cur`` while the path stays within ``band`` of it."""
    return z if cur is None or abs(z - cur) >= band else cur


def simplify(P: np.ndarray, fl: np.ndarray, tol: float = 0.02, ftol: float = 0.05) -> list[int]:
    """Indices of a 3D polyline to keep: Douglas-Peucker within ``tol`` mm, and a
    new move wherever the flow drifted by more than ``ftol`` (the plastic of
    merged pieces is summed, so the total never changes). Written point by
    point, Z would change by microns per move and flip on sampling noise."""
    n = len(P)
    if n <= 2:
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    fl = np.asarray(fl, dtype=float).tolist()  # plain floats: the same numbers, far quicker one by one
    if len(fl) >= n - 1:
        ref = fl[0]
        for k in range(1, n - 1):
            if abs(fl[k] - ref) > ftol * max(abs(ref), 1e-9):
                keep[k], ref = True, fl[k]
    marks = np.nonzero(keep)[0].tolist()
    stack = list(zip(marks[:-1], marks[1:]))
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = P[b] - P[a]
        L = math.sqrt(d.dot(d))  # np.linalg.norm's own sums, without its overhead
        q = P[a + 1:b] - P[a]
        if L < 1e-12:
            r = q
        else:
            u = d / L
            r = q - np.clip(q @ u, 0.0, L)[:, None] * u
        dist = np.sqrt(np.add.reduce(r * r, axis=1))
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.nonzero(keep)[0].tolist()


_BEAD_K = 1.0 - math.pi / 4.0  # Orca's bead: a rectangle with rounded sides, width - height * K across


def bead_ratio(f, h0: float, w: float):
    """Plastic for a bead ``f`` times as thick as Orca sliced it (layer height
    ``h0``, line width ``w``), as a multiple of Orca's: the cross-section is
    ``h (w - h K)``, so 1.9x the thickness holds 1.72x the plastic, not 1.9x."""
    h1 = np.asarray(f, dtype=float) * h0
    return h1 * np.maximum(w - _BEAD_K * h1, 0.25 * w) / (h0 * max(w - _BEAD_K * h0, 0.25 * w))


_E_ONLY = re.compile(r"^G1\s+E(" + NUM + r")(?:\s+F" + NUM + r")?$")
_E_WORD = re.compile(r"\s*E\s*" + NUM)
_IDLE_OK = ("M204", "M205", "M106", "M107", "M73", "M624", "M625", "G17")


def drop_idle_primes(lines: list[str], relative_e: bool = True) -> tuple[list[str], int]:
    """Remove a prime and the retraction after it when nothing is extruded in
    between (left-out support leaves these pairs behind: each would prime the
    nozzle in mid-air). Wipe paths stay, without E. Relative E only."""
    out: list[str | None] = list(lines)
    rel, n, i = relative_e, 0, 0
    while i < len(out):
        code = out[i].split(";", 1)[0].strip()
        if code.startswith("M83"):
            rel = True
        elif code.startswith("M82"):
            rel = False
        m = _E_ONLY.match(code)
        if not (rel and m and float(m.group(1)) > 0):
            i += 1
            continue
        r, acc, j, hits, ok = float(m.group(1)), 0.0, i + 1, [], False
        while j < len(out):
            cj = out[j].split(";", 1)[0].strip()
            if not cj or cj.split()[0].upper() in _IDLE_OK:
                j += 1
                continue
            head = cj.split()[0].upper()
            if head not in ("G0", "G1", "G2", "G3"):
                break
            w = parse_words(cj[len(head):])
            if "E" not in w:
                j += 1
                continue
            if w["E"] >= 0:
                break
            acc -= w["E"]
            hits.append(j)
            if abs(acc - r) < 1e-3:
                ok = True
                break
            if acc > r + 1e-3:
                break
            j += 1
        if not ok:
            i += 1
            continue
        out[i] = _feed_only(code)
        for k in hits:
            ck = out[k].split(";", 1)[0].strip()
            out[k] = _feed_only(ck) if _E_ONLY.match(ck) else _E_WORD.sub("", ck) + "  ; non-planar: no wipe needed"
        n += 1
        i = j + 1
    return [ln for ln in out if ln is not None], n


def _feed_only(code: str) -> str | None:
    f = parse_words(code[2:]).get("F")
    return None if f is None else f"G1 F{fmt(f, 0)}"

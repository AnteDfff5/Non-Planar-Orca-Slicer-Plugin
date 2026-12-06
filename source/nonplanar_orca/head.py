"""The print head as solid boxes around the nozzle tip, built from your measurements.

Coordinates are millimetres from the nozzle tip: +X right, +Y back, +Z up.
The head is a four-sided pyramid from the tip (one clearance angle per side),
clipped by the envelope radius, plus the gantry above it: the way Unlayered
Slicer asks for it. The box queries follow PancakeSlicer's head envelopes
(read for ideas only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class HeadBox:
    name: str
    min: tuple[float, float, float]
    max: tuple[float, float, float]
    infinite_x: bool = False
    infinite_y: bool = False
    nozzle: bool = False
    block: bool = False
    duct: bool = False


@dataclass
class HeadEnvelope:
    id: str
    name: str
    boxes: list[HeadBox]
    tip_flat_radius: float = 0.5
    allowance_radius: float = 0.75
    allowance_height: float = 0.1
    margin: float = 0.3
    lateral_margin: float = 0.3
    provenance: str = ""

    # ---------------------------------------------------------------- queries
    def finite_boxes(self) -> list[HeadBox]:
        return [b for b in self.boxes if not (b.infinite_x or b.infinite_y)]

    def gantry_clearance(self) -> float:
        """Lowest underside of an infinite (gantry/rod) box, or +inf."""
        hs = [b.min[2] for b in self.boxes if b.infinite_x or b.infinite_y]
        return min(hs) if hs else math.inf

    def reach(self) -> float:
        r = 0.0
        for b in self.finite_boxes():
            for x in (b.min[0], b.max[0]):
                for y in (b.min[1], b.max[1]):
                    r = max(r, math.hypot(x, y))
        return r + self.lateral_margin

    def max_slope_deg(self, azimuth_deg: float, gap: float = 0.0, reach: float = math.inf) -> float:
        """Steepest plane rising in direction ``azimuth`` the head can follow.

        A surface rising at slope ``t`` along ``u`` reaches height ``t * p`` at
        distance ``p``; a box with underside ``h`` spanning distances
        ``[pmin, pmax]`` along ``u`` is clear if ``t * pmax <= h + gap - margin``.
        Same rule as PancakeSlicer's ``HeadEnvelope::max_slope``.
        """
        u = (math.cos(math.radians(azimuth_deg)), math.sin(math.radians(azimuth_deg)))
        tan_min = math.inf
        lm = self.lateral_margin
        for b in self.finite_boxes():
            lo = (b.min[0] - lm, b.min[1] - lm)
            hi = (b.max[0] + lm, b.max[1] + lm)
            ps = [c[0] * u[0] + c[1] * u[1] for c in (lo, hi, (lo[0], hi[1]), (hi[0], lo[1]))]
            pmin, pmax = min(ps), max(ps)
            if pmax <= 0 or pmin > reach:
                continue
            pmax = min(pmax, reach)
            under = b.min[2] - (0.0 if b.nozzle else self.margin)
            corners = [(lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1])]
            if max(math.hypot(*c) for c in corners) <= self.allowance_radius + 1e-9:
                under = max(under, self.allowance_height)  # as in ClearanceMap
            num = gap + under
            if num >= 0:
                limit = num / pmax
            else:
                limit = num / pmin if pmin > 0 else -math.inf
            tan_min = min(tan_min, limit)
        if tan_min == math.inf:
            return 90.0
        return math.degrees(math.atan(max(0.0, tan_min)))

    def min_max_slope_deg(self, gap: float = 0.0, samples: int = 72, reach: float = math.inf) -> float:
        """Worst case over all azimuths (a direction-independent safe slope)."""
        return min(self.max_slope_deg(360.0 * k / samples, gap, reach) for k in range(samples))


# ------------------------------------------------------- measured clearance
#: a stock Bambu Lab A1 head (part fan, ducts and silicone sock fitted), as config.DEFAULTS
CLEARANCE_DEFAULTS = {"envelope_radius": 60.0, "angle_xpos": 10.0, "angle_xneg": 10.0,
                      "angle_ypos": 8.0, "angle_yneg": 10.0, "gantry_height": 25.0, "nozzle_height": 4.8}
NOZZLE_HALF_ANGLE = 35.0  # deg from vertical: the usual brass nozzle cone
#: the measured head is built this much steeper than the angles entered (its only
#: safety allowance: no extra margins, the user measured the head). With the box
#: steps the slope it allows ends up about 1.5 deg under each measured angle.
CLEARANCE_SAFETY_DEG = 1.0
_SIDES = ("xpos", "xneg", "ypos", "yneg")


def head_from_clearance(clearance: dict | None) -> HeadEnvelope | None:
    """A head from a few measurements, the way Unlayered Slicer asks for them.

    * ``envelope_radius`` (mm): nothing on the head reaches further than this
      from the nozzle tip. ``0`` means no head model (no collision check).
    * ``angle_xpos`` / ``angle_xneg`` / ``angle_ypos`` / ``angle_yneg`` (deg,
      1..90): for each side, the steepest line from the nozzle tip that still
      clears the heater block, fan duct, probe... measured up from the bed.
      At 90 nothing sticks out on that side; the lower the angle, the further
      that side reaches out.
    * ``gantry_height`` (mm): from the nozzle tip up to the lowest fixed part
      above it (gantry beam, carriage plate). ``0`` = not measured.
    * ``nozzle_height`` (mm): how far the nozzle sticks out below the heater
      block / sock. Below it only the nozzle cone is there; the measured
      pyramid starts at this height. ``0`` = pyramid from the tip.

    The four-sided pyramid (apex at the tip, clipped by the sphere) becomes a
    stack of boxes whose heights grow by 3 % each, each as wide as the pyramid
    halfway up it. The angle that is checked is the angle entered, less
    ``CLEARANCE_SAFETY_DEG`` and the box steps: about 1.5 deg under it on each
    side (the nozzle cone itself clears about 49-55 deg).
    """
    c = dict(CLEARANCE_DEFAULTS)
    c.update({k: v for k, v in (clearance or {}).items() if v is not None})
    R = float(c["envelope_radius"])
    if R <= 0:
        return None
    cot = {}
    for side in _SIDES:
        a = math.radians(min(max(float(c[f"angle_{side}"]) - CLEARANCE_SAFETY_DEG, 1.0), 90.0))
        cot[side] = max(0.0, math.cos(a) / math.sin(a))
    boxes = []
    nh = min(max(float(c.get("nozzle_height") or 0.0), 0.0), R)
    tn = math.tan(math.radians(NOZZLE_HALF_ANGLE))
    h = 0.3
    while h < nh - 1e-9:  # the nozzle cone below the heater (its flat face: curved tops' tip lift)
        h2 = min(h + 0.05, nh)
        r = 0.3 + h2 * tn
        boxes.append(HeadBox(f"nozzle z{h:.2f}", (-r, -r, h), (r, r, R), nozzle=True))
        h = h2
    h, q = max(0.3, nh), 1.03
    while h < R and len(boxes) < 400:
        h2 = min(h * q, R)
        cap = math.sqrt(max(R * R - h * h, 0.0))
        e = {side: min(math.sqrt(h * h2) * cot[side], cap) for side in _SIDES}
        boxes.append(HeadBox(f"hotend side z{h:.1f}", (-e["xneg"], -e["yneg"], h), (e["xpos"], e["ypos"], R),
                             nozzle=h < 5.0, block=True))
        h = h2
    g = float(c.get("gantry_height") or 0.0)
    if g > 0:
        boxes.append(HeadBox("gantry", (-1.0, -15.0, g), (1.0, 15.0, g + 50.0), infinite_x=True))
    name = f"Measured clearance (radius {R:g} mm, sides " + "/".join(f"{float(c[f'angle_{s}']):g}" for s in _SIDES) + " deg"
    if nh > 0:
        name += f", nozzle {nh:g} mm"
    name += f", gantry {g:g} mm)" if g > 0 else ")"
    # the tip allowance of the calibrated PancakeSlicer heads (the nozzle rides
    # on the bead it lays); no other margins: the safety is in the angle
    return HeadEnvelope("custom", name, boxes, tip_flat_radius=0.5, allowance_radius=3.0, allowance_height=1.0,
                        margin=0.0, lateral_margin=0.0, provenance="entered in the plugin settings")


def clearance_summary(head: HeadEnvelope, gap: float = 0.2, reach: float = math.inf) -> dict:
    """What a head allows, for the settings page: steepest slope per side and so on (over the whole head:
    a flat head clears a slope near the nozzle that it doesn't further out)."""
    az = {"xpos": 0.0, "ypos": 90.0, "xneg": 180.0, "yneg": 270.0}
    out = {f"slope_{s}": round(head.max_slope_deg(a, gap=gap, reach=reach), 1) for s, a in az.items()}
    out["slope_min"] = round(head.min_max_slope_deg(gap=gap, reach=reach, samples=36), 1)
    out["reach"] = round(head.reach(), 1)
    g = head.gantry_clearance()
    out["gantry"] = None if math.isinf(g) else round(g, 1)
    return out

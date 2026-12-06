# Changelog

## 0.1.0 (first release)

A rewrite of an earlier non-planar plugin, for stock OrcaSlicer 2.5+.

- Modes: Curved tops, Tilted layers (cut planes from the Cut planes tool, `np:cut` modifiers or automatic cuts
  on leaning branches), Conical, Conformal, and Flat + extras (waves, curved bottoms, catenary bridges).
- Every mode is checked against the print head's measured clearance (one angle per side, envelope radius,
  nozzle length, gantry height): warn, or keep curved tops and bottoms flat where the head would touch.
- Curved shells (Curved tops, and Conformal with *Finish with curved top shells*) are the top of Orca's top
  skin: the flat or conformal layers under them keep only the rest of it, solid (at least one layer, a bridge
  over the infill), then sparse infill. On slopes the shells lie a full layer apart across the surface, with
  the plastic for that. Each shell is its own layer in Orca's preview.
- Conformal: *Finish with curved top shells* makes a top steeper than the layers may lean one continuous
  curved surface instead of steps.
- Supports with cut planes are planned on the part's real shape and printed flat, each piece just before the
  tilted layers reach it; tree supports are re-sliced; columns under support that would start in the air.
- A support interface in another filament on Bambu printers (AMS): one filament change pair of Orca's, purged
  and primed on the prime tower (or into the chute when the tower can't take it).
- Travels: lifted over everything printed higher, retracted when lifted; a final check over the whole file
  keeps every travel and step-down out of printed plastic and lifts over the printer's own moves (Bambu's
  nozzle checks, timelapse, macros).
- Plastic per mm follows the bead area of each new layer thickness; moves over the filament's maximum
  volumetric speed are slowed.
- Settings page and Cut planes tool docked beside the plate; settings stored in the process preset.
- Checked in real OrcaSlicer 2.5.1 (Bambu A1, A1 mini, P1S, X1 Carbon, H2S, P2S, H2D, a generic Klipper
  printer) and 2.5.3 (A1, Prusa MK4S, Voron 2.4, Creality K1C). Printed on an A1; the curved-shell changes
  above are checked by slicing only so far. 59 bugs were found and fixed on the way.

# Non-planar OrcaSlicer plugin

Non-planar printing for **stock OrcaSlicer 2.5+**, as a slicing-pipeline plugin: no forked slicer.

- **Curved tops**: the top shells follow sloped and curved tops instead of a staircase.
- **Tilted layers**: overhangs and leaning parts print in tilted layers. Place cut planes in 3D with the
  *Cut planes* tool, or tilt the whole part.
- **Conical** and **conformal** layers, **waves**, **curved bottoms** and **catenary bridges**.
- Every mode is checked against **your print head's measured clearance**.

**Get it on OrcaSlicer's plugin hub: [Non-planar](https://cloud.orcaslicer.com/app/plugins/plugin-hub/303b49b9-6419-4c2e-87d3-ff3f7a895732)**, or install the file from this repository (below).

Bambu Lab A1 owners: start with the **[A1 guide](A1-GUIDE.txt)** (set-up, head clearance with and without the part
fan, settings per mode). Thirteen **[test models](test-kit/)** come with the settings to try.

> [!CAUTION]
> Non-planar G-code moves the nozzle where a flat slicer never goes. This is experimental software: check
> the G-code in a viewer (see [Checking the result](#checking-the-result)) and watch the first prints.

Ideas from [PancakeSlicer](https://github.com/ZimengXiong/PancakeSlicer) (curved bottom shells, curved
bridges) and [Unlayered Slicer](https://github.com/Unlayered3D/Unlayered-Slicer) (tilted layers above cut planes,
the print head measured as one clearance angle per side), both AGPL-3.0. The code here is our own; a line-by-line
comparison with both found no copied code.

## Install

**From OrcaSlicer's plugin hub:** open the [Non-planar plugin page](https://cloud.orcaslicer.com/app/plugins/plugin-hub/303b49b9-6419-4c2e-87d3-ff3f7a895732) and add it to your OrcaSlicer, then
go on at step 4. **Or by hand:**

1. OrcaSlicer **2.5.0 or newer**, in **Advanced** mode.
2. Download [`nonplanar_orca_plugin.py`](nonplanar_orca_plugin.py) (on GitHub: *Download raw file*).
3. **Plugins → Install local plugin**, pick the file. Orca installs `numpy` and `shapely` for it and asks
   once whether the plugin may start threads (for its notifications): answer Yes.
4. Orca runs the plugin only when it is selected under **Process → Others → Slicing pipeline plugin** (shown
   in **Advanced** mode). Saving in the plugin's windows selects it for you; when it isn't selected, both
   windows show a red banner with a **Select it** button.
5. Press **Space** and run **Non-planar settings**: the settings dock beside the plate, on four tabs:
   **Layers** (the mode; the extras show under *Flat + extras*), **Print head**, **Cut planes** (the Cut planes
   tool itself, with an explanation of cut planes and `np:` modifiers above it) and **Advanced**.

**Updating** (the same on Windows, macOS and Linux):

1. Download the new `nonplanar_orca_plugin.py` (on GitHub: *Download raw file*, not *Save link as*).
2. **Plugins → Install plugin ▾ → Install local plugin**, pick the file.
3. Orca asks *Plugin "Non-planar" is already installed*: click **Overwrite** (Cancel is the default button,
   so pressing Enter keeps the old one).
4. **Orca switches the plugin off after overwriting**: tick **Activate** in the Plugins list again, and answer
   **Yes** when it asks whether the plugin may create a thread (No stops it loading).
5. Open *Non-planar settings*: the title shows the build (e.g. `0.1.0 · build 1a2b3c4`), so you can see that the
   new one is running.

## Quick start

1. **Measure your print head** (below) and enter it on the *Print head* tab, then press **Save**: the settings go
   into the process preset (and with the project); to keep them for new projects, save the preset in Orca.
   Until you do, the plugin assumes a **stock Bambu Lab A1** head (10° right, left and front, 8° back), which
   allows only gentle curved tops.
2. Pick a mode on the *Layers* tab. The default is **Off** (the plugin changes nothing, and says so once when
   you slice); a mode's settings show once you pick it.

| Mode | For | Notes |
|---|---|---|
| **Off** (default) | nothing | |
| **Curved tops** | gently sloped or domed tops, as steep as your head clears (Bambu A1: 5.5–9° stock, 31–44° with the part fan removed) | Orca's flat top layers are cut back under the curved shells, and the shells take the place of the top of Orca's top skin there (top shell layers less the shells stay solid, at least one; sparse infill below). On slopes the shells are a full layer apart across the surface |
| **Tilted layers** | overhangs, arms, leaning branches; **just cut planes**; needs a head that clears the tilt (A1: part fan removed) | with cut planes from the *Cut planes* tool or `np:cut` modifiers; without, leaning branches get automatic cuts, else the whole part tilts |
| **Conical** | mushrooms, flared rims (outward), domes over a cavity (inward) | |
| **Conformal** | wavy or domed tops on a taller part | layers morph into the top; steeper than *Steepest layer slope* it ends in steps, and the plugin says so. *Finish with curved top shells* (e.g. 3) makes the top layers curved shells over the real top instead, so it is one continuous surface. The layers under them still end in steps (a top steeper than the layers can't be reached otherwise), but inside the part, under the shells, as infill |
| **Flat + extras** | waves, curved bottoms, catenary bridges on a flat print | **curved bottoms need supports** (Orca's *Enable support*): they print on the support under a curved underside; waves need none, catenary bridges are for bridges over air. The extras also work with *Curved tops* |

3. **Slice plate**. Warnings show in Orca's notification area: read them, they say what to change.

## Measuring your print head

With the nozzle touching the bed, hold a straight edge against the nozzle tip and, on each side (+X right,
−X left, +Y back, −Y front), find the steepest line that still clears the heater block, sock, fan duct or
anything else. Read its angle from the bed.

| Setting | Meaning |
|---|---|
| Clearance angle | One angle for every side (open *One angle per side* for four). 90° = flush with the nozzle. |
| Envelope radius | Nothing on the head is further than this from the tip. `0` turns the head check off. |
| Gantry height | From the tip to the gantry above it. `0` = not measured. |
| Nozzle length | How far the nozzle sticks out below the heater block. |
| Head check | **Warn** (slice as set and say where the head may touch), **Avoid** (curved tops and bottoms stay flat there) or **Off**. |

**Bambu Lab A1**, measured (use your own numbers if they are smaller). The two heads are very different:

| A1 head | Right (+X) | Left (−X) | Back (+Y) | Front (−Y) | What the head check then allows |
|---|---|---|---|---|---|
| **Stock** (part fan, ducts and silicone sock fitted) | 10° | 10° | 8° | 10° | about 9° to the sides and front, 7° to the back, 5.5° on the diagonals: gentle curved tops and the extras only; no tilted, conical or conformal layers |
| **Part fan, ducts and silicone sock removed** | 45° | 45° | 38° | 45° | about 44° to the sides and front, 37° to the back, 31° on the diagonals |

Both: envelope radius 60 mm, nozzle length 4.8 mm, gantry height 25 mm. See the [A1 guide](A1-GUIDE.txt).

The head is a four-sided pyramid from the tip, clipped at the envelope radius. Its only safety allowance is
1° on each angle; the panel shows what the check uses (about 1.5° under each angle, less on the diagonals).

## Cut planes tool

Open the **Cut planes** tab of *Non-planar settings*, or press **Space** and run **Cut planes** for a panel of
its own beside the 3D view. Both are the same tool, with the same Save.

- **Add plane** where a part starts to lean or overhang, or **Select face** and click the face to cut along.
  *Find leaning branches* places planes for you.
- Place a plane with five sliders: **Move X**, **Move Y**, **Move Z**, **φ (phi)**: tilt left / right (around Y;
  + its face turns right) and **θ (theta)**: tilt towards / away from you (around X; + its face turns towards
  you). The two tilts are independent: changing one never changes the other. Or in the panel's 3D view: the
  blue arrows raise it, the green ring changes φ, the red ring θ, the grey ball slides it.
- With the mode **Off**, saving planes switches it to **Tilted layers** (the mode that uses them).
- Everything above a plane prints in its own tilted layers, after the part below. Each separate piece above
  a plane is a part with its own build direction: the plane's, flat, its own lean, or custom.
- **Save** stores the planes in the process preset (and so in the project), by object name. Orca then slices
  again. Planes turn with the object about Z; a resized, tipped or mirrored object prints without them, with
  a warning.

## Per-object settings

**In the plugin window**: switch **Global / Object** at the top to **Object**, pick the object, change its mode or
settings and press **Save**. Only what you change becomes its own; the rest follows Global (the print head and
limits are always global). **Reset to global** clears it. Settings are kept by object name.

**With `np:` modifiers** (they win over the window's settings): add a modifier to the object (right click →
*Add modifier*) and rename it:

| Name | Effect |
|---|---|
| `np:off` | no non-planar processing |
| `np:curved_tops shells=4 max_angle=30` | curved tops, with overrides |
| `np:tilted angle=20 dir=90` | tilted layers |
| `np:conical angle=15 inward` | conical layers |
| `np:conformal max_angle=20` | conformal layers |
| `np:cut` | a cut plane: a thin box whose thinnest axis is the plane's normal; its shadow bounds the cut |
| `np:block` / `np:enforce` | no curved tops inside / curved tops only inside the modifier's shadow |

## Supports

- With tilted layers Orca plans supports on the part's **real shape**, not on the tilted layers drawn flat.
- With cut planes the supports print **flat**, at Orca's heights, each piece just before the tilted layers
  reach it, at Orca's speed for it.
- The plugin leaves out support that would land inside the part, under the bed, on a cut plane's gap, or
  hold nothing up.
- **Tree supports** with cut planes are planned like ordinary trees. They print flat under the planes and in
  the tilted layers above them, a whole branch section at a time.
- Any support that would still start in the air gets a column under it, and the plugin says how much is
  left in the air.
- Orca runs no plugin step when only support settings change: slice the object again after changing them.

### Support interface in another filament (Bambu printers)

- Each support piece prints in the filament Orca planned it in (for example a PETG interface under PLA).
- When Orca's section of that filament comes too late for the tilted layers, the plugin adds **its own
  filament change**: a copy of Orca's change (cut, load, purge), Orca's purge and priming on the **prime
  tower**, the interface, and the change back. Orca's own change that now prints nothing is left out, so
  there is one change, not two.
- If the prime tower can't be used (Orca builds it on after that layer, or something tall stands near it),
  the change purges everything into the chute instead (Orca's purge plus its tower share, 20 % more).
- **H2D (two nozzles):** the plugin adds no filament changes of its own (Orca heats the other nozzle around
  its own changes). A piece Orca has no section of its filament for in time prints with the filament loaded,
  and the plugin says so.
- **Other printers** (Prusa MMU, toolchangers): pieces go in Orca's own sections of their filament; the
  plugin adds no filament changes there.

## Printers

- **Checked in OrcaSlicer 2.5.1** (G-code, on a part with cut planes, supports and an interface in another
  filament): Bambu Lab A1, A1 mini, P1S, X1 Carbon, H2S, P2S, H2D, and a generic Klipper printer. Printed:
  the A1.
- **Checked in OrcaSlicer 2.5.3** (A1): the same G-code as 2.5.1 for waves, curved bottoms, catenary bridges, a
  cut plane and the interface in another filament. Prusa MK4S, Voron 2.4 350 and Creality K1C with their stock
  profiles (a cut plane, top waves, curved tops, a catenary bridge; exported G-code): every part reshaped, no
  move into printed plastic, Klipper's `PRINT_START` / `EXCLUDE_OBJECT` and Prusa's `M486` kept.
- Orca's own checks you may meet on P1, X1 and H2 printers (not the plugin's):
  - PLA with PETG: turn on *Preferences → high/low temperature mixed printing*.
  - "Prime tower is too close to an exclusion area": drag the tower to a free spot on the plate.
  - PETG on the Cool Plate is refused: choose another plate.
- **Other printers:** your printer's own macros and pauses (Klipper's timelapse, `PAUSE`, `M600`...) move
  the nozzle by paths the plugin can't see, so it lifts over everything printed before them. A macro that
  doesn't bring the nozzle back to where it was isn't safe with non-planar layers.
- If Orca closes while exporting, please open an issue with Orca's log (*Help → Show Configuration Folder*,
  `log`): it happened once here, before the plugin's step had started, and not again.
- **Status:** printed on a Bambu Lab A1. The newest changes in 0.1.0 (curved shells that replace the top of
  Orca's top skin, shells a full layer apart on slopes, conformal top shells) are checked by slicing in real
  OrcaSlicer 2.5.3, not printed yet: watch those prints.

## Checking the result

- **Bambu Lab printer profiles**: Orca's own preview shows the non-planar result (its statistics and filament
  change count are those of the flat plan).
- **Other printers**: Orca's preview shows the flat plan; open the exported file in
  [`viewer/gcode-viewer.html`](viewer/gcode-viewer.html) (download it and open it in a browser; works offline).
- [`test-kit/`](test-kit/): thirteen small test parts, from safest to boldest, with the settings to use and
  what to look for.

## Limits

- 3-axis printers only.
- Stock Orca makes layers only up to the part's real height, so tilted layers come out thicker (up to 4x).
  The plugin tells you which layer height gives tilted layers of the height you want.
- *Label objects* must be on (Others → G-code output).
- Objects that share a name are told apart by size and place; if that fails the export stops and asks you to
  rename them.
- Tilted, conical and conformal layers keep parts, modifiers and painted colours to about 0.3 mm.
  Interlocking beams are not rebuilt.
- Time estimates are those of the flat plan.
- No part fan? Thick tilted layers sag on overhangs: print them slower.

## Source

The plugin file is the package in [`source/`](source/) bundled into one file, with every module kept as readable
text inside it. To build it yourself (Python 3.12+, nothing else needed):

```
cd source
python3 build_plugin.py        # writes source/dist/nonplanar_orca_plugin.py
```

The result is the same file, byte for byte, as `nonplanar_orca_plugin.py` here.

## Reporting a problem

Open an issue with: the exported G-code, screenshots of the plugin's message and of the Preview, photos of the
print with light from the side, the plugin's settings (a screenshot of each tab) and Orca's log (*Help → Show
Configuration Folder → log*, the newest `python_*.log`).

## Authors

**AnteDfff5**, with Claude as co-author.

## License

GNU Affero General Public License v3.0 or later (see [LICENSE](LICENSE)).

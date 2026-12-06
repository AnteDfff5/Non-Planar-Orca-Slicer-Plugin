# Test kit

Thirteen small parts: seven features, safest to boldest, a slope ladder for checking your clearance numbers,
three parts for the extras under **Flat + extras** (see *The extras* below), and two test prints, the
upside-down L and the wavy plate.
Every test below was sliced in real OrcaSlicer (2.5.1 and 2.5.3, *Bambu Lab A1 0.4 nozzle*, *0.20mm Standard
@BBL A1*) with the settings given and the clearance numbers below, and the G-code checked. No head collision
was reported.

## Your clearance numbers

Measured on an A1, with two different heads: use the column for yours. Measure yours as below and use your
own numbers if they're smaller.

**The tests below assume the modified head** (part fan, ducts and silicone sock removed, the 45° numbers). With
the stock head only test 1 and the extras E1–E5 work: the head check keeps the rest flat or warns.

| Setting (Print head) | **Modified A1**: part fan, ducts and silicone sock removed | **Stock A1**: fan, ducts and sock fitted |
|---|---|---|
| +X side (right) | 45° | 10° or less |
| −X side (left) | 45° | 10° or less |
| +Y side (back) | 38° | 8° or less |
| −Y side (front) | 45° | 10° or less |
| Hotend envelope radius | 60 mm | 60 mm |
| Nozzle length below the heater | 4.8 mm (Bambu: 4.76) | 4.8 mm |
| Gantry height above nozzle | 25 mm (Bambu's value) | 25 mm |
| Warn above tilt (Advanced) | 25° | 25° |
| Max print height (Advanced) | 250 mm | 250 mm |

With the fan and sock removed the check allows slopes of about 44° to the sides and front, 37° to the back
and 31° on the diagonals; with the stock head about 9° to the sides and front, 7° to the back and 5.5° on the
diagonals (gentle curved tops only).

### Measuring them

You need about 10 minutes, with the printer off and the nozzle cold, plus a
ruler or calipers. A phone with a level app is optional.

1. **Nozzle length below the heater**: from the nozzle tip up to the bottom of the silicone sock.
2. **Side angles**: on each side (right, left, back, front), find the lowest part that sticks out: the sock edge, a cover, a screw head, a cable clip. Measure
   - **out**: horizontal distance from the centre of the nozzle tip to the outer edge of that part;
   - **up**: height of the bottom of that part above the nozzle tip.

   The angle is tan⁻¹(up ÷ out). For example, 6.5 up and 9 out gives 35.8°.
   Check two or three parts per side, near and far, and use the **smallest**
   angle, rounded down. With a level app instead: put one end of a straight
   ruler on the nozzle tip, tilt it up towards that side until it touches the
   head, and read the ruler's angle from horizontal.
3. **Gantry height**: from the nozzle tip up to the underside of the X gantry (the beam the toolhead runs on).
4. **Envelope radius**: the distance from the nozzle tip to the farthest point of the toolhead. 60 mm is fine.

Enter them under **Print head** (open *One angle per side* for the four sides) and save. The line under
the fields shows what the check will use: about 1.5° under each angle (1° safety plus the model's steps),
and less on the diagonals, where the pyramid's corners reach furthest.

### Checking them on the printer: `08-slope-ladder.stl`

Four ramps at 25°, 30°, 35° and 40°, each rising towards +X (right), 25 mm apart.

1. Layers tab: **Curved tops**, *Steepest curved slope* `40`. Slice.
2. The plugin curves only the ramps the head can follow in that direction; the steeper ones stay planar
   (stair steps). Check the Preview.
3. Print it and look at the curved ramp, and the side and top of every ramp,
   for scuffs or a shiny, smeared strip where the hotend touched.
4. That tests the head's right side. To test the others, rotate the part
   on the plate about Z before slicing:
   - 180° tests the left side;
   - +90° tests the back;
   - −90° tests the front.

Clean ramps mean the numbers are safe. Scuffs on a ramp the plugin curved mean
an angle is too large: lower that side's angle.

## Once, before the first test

1. Install the latest `nonplanar_orca_plugin.py` from the top of this repository (Plugins → Install local plugin).
   Installing over an older version leaves it *Inactive*: tick it again in the
   Plugins dialog. On the first slice Orca asks whether the plugin may use
   *open* (it reads and rewrites the G-code): answer **Yes**. It may ask a few
   times after an update.
2. Printer *Bambu Lab A1 0.4 nozzle*, process *0.20mm Standard @BBL A1*, slicing pipeline plugin *Non-planar*.
3. Press **Space**, run **Non-planar settings** (it docks beside the plate), and open **Print head**.
   - Open *One angle per side* and enter the four angles from the column for **your** head (modified or stock).
   - *Envelope radius* `60`, *Nozzle length* `4.8`, *Gantry height* `25`, *Head check* **Warn**.
   - **Advanced** tab: *Warn above tilt* `25` (above about 30° the A1 nozzle's flat tip gets close to the
     material; 25° leaves a margin), *Max print height* `250`.
   - Save.
4. With no part-cooling fan, PLA overhangs and small layers need time to cool.
   In the filament settings (Cooling), turn on *slow printing down for better
   layer cooling* with a layer time of about 12 s. PETG copes better without a fan.
5. Import each file **without rotating it**: the directions below assume the orientation it loads in.

Bambu profiles show the non-planar result in Orca's **Preview** right after slicing.
Look at it before every print.

Settings saved in the docked **Non-planar settings** panel and planes saved in
the **Cut planes** tool go into the process preset, so **Slice plate** lights
up and slices again. Settings saved in **Plugins → Config** don't make Orca
slice again; after those, change any Orca setting and back.

## The tests

| # | File | Settings | What it shows |
|---|---|---|---|
| 1 | `07-wave-coaster.stl` | Layers tab: **Flat + extras**. Extras: **Waves** → *Top shells*, *Ripple*, height `0.4`, wavelength `12`. | Ripples in the top surface, only half a layer high, so very little can go wrong. |
| 2 | `01-ramp-15deg.stl` | Layers: **Curved tops** (defaults: 3 shells, up to 25°). | A 15° slope printed smooth instead of in stair steps. |
| 3 | `02-dome.stl` | Layers: **Curved tops** (defaults). Where the head clears less than the dome's slope (on the diagonals), the plugin says *curved up to N deg instead* and lowers the limit by itself. | A smooth dome; the top shell is one spiral. |
| 4 | `06-mushroom.stl` | Layers: **Conical**, cone angle `15`, *Grows outward*, start at `1`. | The 40° cap printed on cone-shaped layers, so it overhangs only 25°. |
| 5 | `03-bracket-45deg.stl` | Mode doesn't matter. **Cut planes tool** (Space → "Cut planes", then OK): pick the object, **Add plane**: height `8`, tilt `20`, dial pointing at the arm (0°, +X). Under *Move the plane's centre* set X to `−3` so the plane passes through the inner corner. The panel should say the layers are *1.59× thicker*, with no red warning. Save, slice. Orca warns about a "floating cantilever": that's its planar check, ignore it. | A 45° overhang (an L with a sloped underside) printed on 20° tilted layers. |
| 6 | `05-leaning-column.stl` | **Cut planes tool**: **Find leaning branches** (it places a 25° plane at about 8 mm). Save, slice. | Automatic cut for a column leaning 30°. |
| 7 | `04-y-branches.stl` | **Cut planes tool**: **Add plane**: height `11`, tilt `0`. Two parts appear. Set both to **Follow its lean** (25°, limited by the max tilt). Save, slice. | Two branches leaning apart, each printed along its own lean. |
| 8 | `12-upside-down-l.stl` (60 × 30 × 60 mm, arm towards +X, underside at 30 mm) | Layers: **Tilted layers**. **Cut planes tool**: **Add plane**, *Move Z* `24`, *φ* `+20` (tilting towards the arm). **Support** on (*Normal* or *Tree*). Optional: *Support/raft interface* filament 2 and the prime tower on. | The arm on tilted layers over flat support; with filament 2, one filament change pair, primed on the tower. |
| 9 | `13-wavy-plate.stl` (50 mm round, waves up to 2.5 mm, about 38°) | Layers: **Conformal**, *Steepest layer slope* `25`. Then again with *Finish with curved top shells* `3`. | Layers morph into the wavy top; where it is steeper than 25° they end in steps, and the plugin says so. With top shells: one continuous curved top over the steps. |

For tests 5–7, objects with saved planes print in segments whatever mode is
chosen in the Layers tab. If the part is turned on the plate after you place
the planes (Arrange may do it), the planes turn with it. The directions in the
table are for the part as it loads.

## The extras (Flat + extras)

Layers tab: **Flat + extras**, then turn on one extra at a time in the *Extras* cards below the mode cards and
press **Save**. Each file below shows one extra; leave the others off so you can tell what changed.

| # | File | Orca settings | Extras settings | What to look for |
|---|---|---|---|---|
| E1 | `07-wave-coaster.stl` (60 × 60 × 3 mm) | as it is | **Waves**: *Where* `Top shells`, *Pattern* `Ripple`, *Height* `0.1`, *Wavelength* `12` | A rippled top surface; the waves stay within half a layer. |
| E2 | `10-wave-block.stl` (40 × 40 × 20 mm block) | *Sparse infill density* 15 % or more | **Waves**: *Where* `Sparse infill`, *Pattern* `Waves`, *Height* `0.1`, *Wavelength* `20` | In Preview (*Line type*, only *Sparse infill* shown) the infill lines go up and down a little, so layers lock into each other. The outside looks normal. |
| E3 | `10-wave-block.stl` again | as it is | **Waves**: *Where* `Whole object`, *Pattern* `Waves`, *Height* `1`, *Wavelength* `30`, *Flat base* `2` | Every layer above 2 mm waves, including the top; the sides show the waves as a wavy layer pattern. |
| E4 | `09-vault-curved-bottom.stl` (60 × 20 × 14 mm: two legs and a slab whose underside arches up 1.5 mm, about 8° at the legs) | **Support** on (*Normal* or *Tree*), threshold 30° | **Curved bottoms**: *Curved bottom shells* `Automatic` (or `2`), *Steepest underside* `10` | Under the arch, the first layers on the support follow its curve instead of flat stair steps. Look at the underside after removing the support: smooth, not stepped. |
| E5 | `11-bridge-span.stl` (two pillars, a 30 mm bridge 12 mm up) | **Support off** | **Catenary bridges**: on, *Sag* `0.0125`, *Shortest bridge* `4` | The bridge lines dip slightly in the middle (about 0.4 mm over 30 mm) instead of being flat, anchored on the pillars; the layer above gets a little more plastic over the dip. |

For E4 and E5, a print matters more than the Preview: look at the underside of the arch and of the
bridge, with light from the side.

## Reporting a problem

Open an issue on this repository with, for the test concerned:

1. **Preview screenshot.** In Orca's Preview, a side view of the part with the
   layer slider in the middle of the non-planar part. Colour by *Line type*.
2. **The plugin's message.** Orca shows it as a notification after slicing, e.g.
   *non-planar: 2970 moves remapped…*. A screenshot is fine.
3. **Photos of the print.**
   - The non-planar surface with light from the side, so steps or ripples show.
   - For tests 4–7, the underside of the overhang.
4. **Anything odd.** Nozzle scuffs, gouges, stringing, or a part knocked loose.
   Also any error text from Orca.

For the clearance check, also add:
- your measured numbers;
- a front and a side photo of the toolhead with a ruler held next to the nozzle tip;
- a screenshot of the Print head tab.

## While printing

- Watch the first non-planar layers of each new test (for tests 5–7, the layers
  just above the cut). Be ready to pause or stop on the printer.
- A tilted layer starts and ends higher than flat layers. If the nozzle drags
  over the part, stop and open an issue with a photo.
- The A1 moves the bed in Y. Keep the plate clear of other objects around the test part.

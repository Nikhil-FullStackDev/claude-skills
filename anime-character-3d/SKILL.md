---
name: anime-character-3d
description: Build a smooth, cel-shaded 3D character (.blend + .glb) that matches a 2D character sheet, turnaround or anime illustration, using headless Blender Python - measures the drawing, sculpts body and clothes from signed-distance volumes, builds hair from tapered locks, projects the drawn shadows onto the model, adds ink outlines and swappable expressions, and publishes a web viewer. Use this whenever the user gives a character picture or model sheet and wants a "3d model", "3d version", GLB/FBX/Blender file, game character, VTuber or figurine-style model of it, says it must "look exactly like this", or complains that a 3D character looks blocky, even if they never mention Blender. Also use it to rig and animate such a model by copying the motion of a video clip.
---

# 2D character sheet to 3D anime model

The result looks right when the model is **measured from the drawing** and the drawing's own shadows, lines and
colours are carried onto it. It looks like a "block model" when it is assembled from primitives by guesswork and lit
with ordinary lights. Everything below serves that one idea.

## Setup
- Needs Blender 5.x. On Windows: `C:\Program Files\Blender Foundation\Blender 5.x\blender.exe`, usually not on PATH.
  If missing, ask before installing. Its Python has numpy, OpenImageIO and openvdb, but not PIL or scipy.
- `scripts/compare.py` runs on system Python with numpy, pillow and scipy.
- Run Blender as `blender -b ... </dev/null 2>&1 | grep -A9 "Trace\|Error"`. Python errors do not change Blender's
  exit code, so grep for them. Run anything over 2 minutes in the background.

## Three ways to build
1. **Data-driven (start here for any new character).** Describe the character in one `character.json`, run one command:
   ```
   python scripts/measure.py sheet.png out/measure          # finds figures, palette, gridded zooms to trace from
   python scripts/run.py character.json out --stage prep    # check out/work/regions_*.png: did each part claim its pixels?
   python scripts/run.py character.json out --stage build   # model + renders + comparison with the sheet
   python scripts/run.py character.json out                 # + .blend, .glb and web viewer
   ```
   Format: `references/character_format.md`. A complete runnable example (girl, teal bob, blouse, skirt) is in
   `references/sample/`; copy its `character.json` and replace the measurements.
2. **Custom code**, for details the format cannot express (fists with curled fingers, laces, armour, warped detail sheets).
   Use `scripts/sdfkit.py` and borrow from `references/example/`. Open the generated `out/work/model.blend` in a Blender
   script, replace just that mesh, keep its name, then run the export step.

3. **Posed illustration** (one picture with a pose, scenery, flowing coat, armour): follow `references/posed_picture.md`.
   Model him *in the drawn pose* and in the picture's own pixels, so the drawing fits the front exactly. This reached 0.96
   overlap from a single picture with a detailed background, and looked right on the first build.

The first build only gives a correct base. Expect 4-8 rounds of compare and fix before it looks like the drawing, so budget
for that rather than delivering the first result.

## Bundled files
| File | Use |
|---|---|
| `scripts/measure.py` | figure boxes, centre columns, palette, gridded pictures |
| `scripts/run.py` | the whole pipeline; finds Blender itself |
| `scripts/prep.py`, `build_character.py` | the steps behind it: textures and measurements, then Blender geometry and materials |
| `scripts/paint_face.py` | six vector expressions from a few measurements |
| `scripts/sdfkit.py` | modelling kit for custom parts |
| `scripts/costumekit.py` | trims cut from colour masks, flowing cloth sheets, collars, belts that close round the back, seamless picture + cel materials |
| `references/posed_picture.md`, `references/posed/` | method and full source for a character built from one posed illustration |
| `assets/heads/stern_young_man.blend` | ready head, ears, neck and six expressions, for "use the same face" requests |
| `scripts/render_views.py`, `compare.py` | transparent views (`--clay` for form), silhouette overlap and overlay |
| `scripts/export_glb.py`, `unlit.py` | decimate, bake, save, make unlit |
| `assets/viewer.html` | three.js viewer; adapts to model height and to `faces.json` |
| `references/character_format.md` | every field of `character.json` |
| `references/lessons.md` | symptom -> cause -> fix; read it when something looks wrong |
| `references/sample/` | runnable test character |
| `references/detailed/make_character.py` | full settings of a detailed character, written by a script; best template for spiky hair, jackets and turned shoes |
| `references/example/draw_shoe.py` | sneaker redrawn as line art: side, toe, heel |
| `references/example/` | source of a highly detailed custom character; copy techniques, not numbers |
| `references/minimal_example.py` | smallest `sdfkit` script |

## Workflow

### 1. Read the reference
Zoom into every panel: front, side, back, face, hands, shoes, palette. List what makes this character
recognisable (hair shape, brow angle, garment cut) and which areas are never drawn. State those as your own guesses in
the final message. If several pictures disagree, use the turnaround for shape and the illustration for style.

**Only one picture?** It still works: leave out `side` and `back`, and say that sides and back are invented. Say once that a
side and back view would improve it, but do not wait for them. For a posed or
detailed illustration do not straighten the pose: use way 3. Straighten it only if the user needs a neutral pose for rigging.

### 2. Measure, in sheet pixels
Run `measure.py`, open its pictures and write `character.json`. Check that the head and foot rows and `cx` are right first,
because everything hangs off them. If captions or frames confuse the detection, pass `--box`. Then run `--stage prep` and
look at the region pictures: a part that claimed the wrong pixels gets wrong widths *and* a wrong texture. Fix `colors`,
`rows` or `boxes` before building.
Open the textures in `out/work/*.png` too, hair first: they should show clean strands in the hair's own colours. If skin or page
colours show, use `pure`, `ramp` and `source` (see the format reference). Zoom into the sheet with a pixel grid and read numbers
off it instead of estimating. Mirror a leg or arm only if the drawn stance really is symmetric.

### 3. Sculpt by part
Build shirt, trousers, arms, head, ears, neck and shoes separately, so ink lines and colours break where the drawing's do.
- Body and cloth: `loft` with superellipse exponent ~2.1 (limbs) to 2.35 (torso). Join with `smin`, whose radius controls
  how soft the seam is. Hollow the sleeves, hems and collar: solid ends are an instant giveaway.
- Head: a loft from front and profile outlines, plus small Gaussian bumps for nose, brow and lips. Keep features shallow;
  the face is drawn, and strong relief fights the drawing from other angles.
- Fists: metacarpals fanning from the wrist, a palm, a knuckle ball and three `cone`s per finger rolled into a spiral, then
  the thumb (`build_arm`). Keep the blend between fingers under 1 px so they stay distinct, and fill the middle of the
  spiral so it is a shallow dimple; a deep hole collects black ink.
- Check with `--clay` now. Fixing shape later means redoing the texture work.

- Shoes: always one part per foot, with `yaw` and `turn`, and redraw side, toe and heel as line art (`drawn`, copy
  `references/example/draw_shoe.py`). On a full-body sheet a heel is only some 40 px wide, so projected pixels turn to mush there.
  The sole line must meet at the same row in all three pictures. Look at the feet close up from front, back, both sides and
  behind at 3/4; full-body renders hide mistakes here. The heel belongs under the trouser hem, toes outward as drawn.

### 4. Hair
Hair decides whether people recognise the character. Use 60-100 tapered, lens-shaped locks, each traced from a visible
clump in the drawing as 3-4 points in that view's pixels, then lifted onto an ellipsoid shell round the skull.
Layer them: silhouette spikes, side, back, fringe last. Put a dark cap underneath so no scalp shows. Trace each view
separately; a lock traced at the back must not wrap round over the ear. Then fuse the locks and a solid crown with a fine
voxel remesh (~0.2 px) and light smoothing, so buried roots vanish, and project the sheet's drawn strands and highlights
onto the result (`hair_ref.py`), blending views by skull direction rather than by lock normal. See `references/example/hair.py`.

### 5. Transfer the drawing
- **Cel shadows:** convert the sheet's cloth and skin to a shade mask per view, project front/back/side, blend by surface
  normal, and *threshold after blending*. That gives crisp edges and no projection seams (`proj` in
  `references/example/build.py`, `masks` in `paint.py`). Push the same mask slightly into the surface as relief.
- **Keep the mid-tones:** ramp the threshold over most of the mask range (`soft=(.12,.95)`). A narrow step turns every light
  fold into full shadow and makes the cloth look heavy.
- **Extra detail sheets** (arms, hands, armour): warp their drawn shading onto the model's own outline row by row, left edge
  to left edge and right to right (`references/example/arm_ref.py`). This gave muscles, tendons and finger creases that
  hand-placed strokes did not. If the user has only a full-body sheet and hands look plain, ask for a detail sheet.
- **Face, seams and logos:** redraw as vector shapes on a high-resolution canvas. Upscaled sheet pixels look blurry.
- **Expressions:** one texture per expression on the same head, stored as extra materials with a fake user.
- **Ink:** `outline()` with 0.4-0.7 px width; thinner on ears and hair, thicker on cloth.
- **Lighting:** emission/unlit materials and the `Standard` view transform. AgX or Filmic changes the palette.

### 6. Compare, fix, repeat
This is where most of the quality comes from. `run.py` renders every view and writes `compare_*.png`. By hand:
```
blender -b model.blend --python scripts/render_views.py -- out/v --az 0,-90,180
python scripts/compare.py sheet.png x0,y0,x1,y1 out/v_0.png out/cmp_0.png
```
Open the comparison image: the number only covers the silhouette. Then compare close-ups of the face, hair from 4 angles,
hands and shoes. Fix the biggest visible difference first. Aim for IoU of 0.95 or more in front and side, then judge
shadows, hair clumps and face by eye. Also look at 3/4 views, where projection faults show and the sheet cannot help.
Views on a sheet often disagree (the example's back view stands narrower than its front, so it only reaches 0.80 there).
Pick the front as the truth, compare the back by part, and tell the user.
Do this from the first build; eyeballing alone misses errors such as a foot that is too short in profile.

To test one part quickly, run prep, then `ONLY=Shoe,Pants blender -b --factory-startup --python scripts/build_character.py -- out/work`
(about 30 s instead of several minutes) and render a close-up with `render_views.py --target 0,0,0.08 --ortho .6`.

### 7. Export and deliver
```
blender -b model.blend --python scripts/export_glb.py -- config.json output/character
```
`run.py` writes `out/work/export.json` with triangle and texture budgets and makes the viewer. Bake every part whose material
is procedural, because glTF cannot carry node graphs. Around 200-270k triangles total; lower `tris` for games.

Serve `out/viewer` over HTTP and click every view and expression. The face material must be named `Face` and the ink
`Outline`. Publish it if an artifact tool is available, and give the user the .blend and .glb.

Preview many angles from **one** Blender process at about 600 px (8 views in under 30 s). Several at once compete for the
graphics card: the same views took over two minutes and one render failed. Never run two that write the same files.

## Before showing the result
Check each of these close up, from the final export and not only the test build:
- hair from front, both sides and back; no skin or page colour in it, no oversized tuft
- shoes from behind and behind at 3/4; toes outward, heels under the hem
- wrists, neck, ears and hips; no specks, steps or gaps
- both hands: clear of the clothes from every side (`references/posed/clear.py`), readable from the front
- every expression in the viewer
- trims and belts from the side (do front and back halves meet?), and nothing floating off the body
Fix what you can and name the rest. Users notice the areas the full-body pictures hide.

## Animate it from a video
When the user gives a clip and wants its movement on the model, read `references/animation.md` and start from the scripts in `references/animation/`:
track joints by eye on gridded key frames, solve them in 3D, skin the model, compare beside the clip, and score the finished rig.
Before showing it, check it as **movement**: no limb spinning on itself, no jerky steps, and every punch pulling back, extending and returning
(`joint_check.py`, `motion_check.py`, consecutive frames from the front and the side). Good stills hid all three faults once.
Before delivery look at **every frame from four sides** and run `limbhit.py` and `hinge.py`: a leg bent sideways for one frame or a hand inside a thigh never shows in the clip view or in the score (section "Every frame from every side").
If the user names a target such as "99 % of the motion", settle the tolerance first and say what one camera can prove (top of `references/animation.md`).
Check every kick and landing for **feet**: sole direction, human ankle, hips turning with the feet, legs never crossed (`feet.sh`, `legcross.py`; section "Feet in the air").
Check every strike for **force**: wind-up, hips, strike, return, planted foot and hand, seen from the side as well (`force.py`, `bodyview.py`; section "Force" in `references/animation.md`).
Check that the body **could exist**: joint limits (`human.py`), planted feet (`slide.py`), no trembling (`shake.py`), and a face that follows the clip (`facetrack.py`).
Check that it **flows**: `pops.py` finds joints that twitch for one frame (the usual reason for "robotic"), `depop.py` removes them. Give the hands real **finger joints** from the start
(`handbuild.py`, `handpose.py`, `handaim.py`), so fists open and close instead of being swapped. And **walk round him** before delivering (`orbit.py`, `osheet.py`): the front view hides depth faults.
Then check the **head** (turn, nod, tilt: `headcmp.py`; trembling from frame to frame: `headshake.py`), how it sits **in the collar** (`collarcmp.py`, `collarcheck.py`) and the **arms and hands alone**, enlarged, over the whole clip (`look.sh`, `armcmp.py`). They are what the viewer watches in a fight, and a high joint
score hid wrong arms once: the solved body was too big, so the arms were folded in depth to fit (`scalecheck.py` shows it).
Last, test the finished motion with `blind.py`: random frames marked again without looking at the model or the old marks. It gives the fairest number, shows how
exact marking by eye is at all, and finds wrong or missing marks. When the model scores about as well as the old marks do, stop and report.

## Clean up
Renders and `.blend1` backups reach several GB within a few rounds. Once a new version is delivered, delete superseded frame folders, test
images, backups and copies identical to the delivered files. Keep the final files, the scripts, the textures and the one `model.blend` they need.
Do not touch folders another session is using, and ask before removing an earlier delivered version or another character.

## Finish honestly
- Say "close match" and list the remaining differences. A volume cannot reproduce every line of a drawing whose views
  do not fully agree, so do not claim "exact". Give the measured overlap and what you did not test.
- State whether there is a rig. The build makes none (the animation step adds one), and painted expressions do not move the jaw.
- Point out real brand marks or someone else's character before the user sells or publishes the model.

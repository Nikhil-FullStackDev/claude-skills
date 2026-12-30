# One posed illustration -> 3D

Full source: `posed/` (`prep.py`, `head.py`, `build.py`, `shot.py`). Copy the folder, put the picture beside it as `sheet.png` (and a turnaround, if there is one, as `sheet2.png`),
then replace the polygons, row tables and colours. Run in this order; the build takes about a minute:
```
python prep.py                                             # masks, textures, trims -> work/ ; LOOK at work/regions.png
python cape.py                                             # back of the cape, emblem, relief masks; needs sheet2.png. No turnaround? skip it and drop CapeV, Emblem and the 'Cape' texture from build.py
blender -b --factory-startup --python head.py              # shared face + hair traced from this picture
blender -b --factory-startup --python build.py             # -> work/model.blend, work/export.json   (ONLY=Gold,Coat builds parts)
blender -b work/model.blend --python shot.py -- work/v f:0:512:768:1536 b:180:512:768:1536     # name:azimuth:col:row:height px
blender -b work/model.blend --python clear.py              # do the hands touch or cross the clothes?
blender -b work/model.blend --python SKILL/scripts/export_glb.py -- work/export.json out/name
```
`f` renders pixel for pixel over the picture, so compare it with `work/figure.png` directly. The numbers in `shot.py` and
`k.configure` belong to a 1024x1536 picture: height in metres, height in px, centre column, foot row.

## Order of work
1. **Classify colours** (gold, red, skin, dark, sky) with simple RGB rules and view the result. Good classes do most of the tracing.
2. **Coarse window polygon per part**, AND the figure mask. Exact edges come from the drawing, not from the polygon.
3. **Texture per part**: keep only that part's clean pixels (eroded 3-4 px, no skin, sky, floor or trims), extend them a few px, then
   fade to the part's plain colour. Without the fade, hidden areas become long smears.
4. **Bodies** as lofts with [row, left, right] tables read from the picture; depth is invented (limbs about 0.96 of the width).
5. **Trims** (`plate`): the colour mask pushed out of the body it sits on, with a ridge. No tracing needed. Close bands behind with `rings`.
6. **Cloth** (`sheet`): the drawn outline lifted to `y = depth(x, z)`. Use one sheet for the back (its front shows the lining, its back
   the outside with a coloured hem) and more sheets for front panels. Fill the outline where legs or hands cover it.
7. **Collar** (`strip`): columns of bottom and top points; list real folds in `sharp`.
8. **Materials** (`material`): the picture only where the surface faces the viewer, elsewhere 3-tone cel shading from 3D noise in the
   same colours. Give flowing cloth `fold=True` with a `flow` so its folds run down the cloth.

## Hands must hang free
A drawn hand in front of a coat gives no depth, so a modelled one easily ends up inside it. Users see that at once.
- `clear.py` counts crossings and the smallest gap. Demand 0 crossings and at least 40 px of air (about 5 cm) for BOTH hands before showing anything.
- If hand and cloth also overlap in the front view, swing the arm out: `K.move(part, swing)` with `material(..., rest=True)`.
  The drawing stays glued to the moved part. Move everything worn on that arm (trims, hand, ribbon) by the same function.
- Paint what the hand used to hide (here a red strap) with the median colour of the cloth right next to it, or a seam shows.
- The front overlap score drops (0.96 to 0.92 here). That is the price of a hand people can see; say so.

## When a turnaround arrives later
Keep the front from the illustration and take back and side from the sheet (`cape.py`):
- Small sheet drawings are redrawn as flat polygons in the sheet's own pixels, supersampled, then warped row by row from
  drawn edge to drawn edge onto the model's outline. Remember that x is mirrored when seen from behind.
- `material(..., face=1)` shows a drawing on the back. Emblems and gold lines on cloth are `plate`s whose base is `y - depth(x, z)`.
- Cut emblems from the sheet's big detail panel, not from the small figure.
- Tuck the cape's top edge into the shoulders and check it from the side; a constant depth there leaves it floating.

## Reusing a face
Load Head, Ear_R, Ear_L and Neck from `assets/heads/`, scale by eye-to-chin height, put the chin on the drawn chin row. Trace only the
fringe and outline spikes from the new picture, and repaint the faces (`paint.face`) so the fringe shadow fits the new hair.
The six expressions come along. Side and back hair drawings are in `assets/heads/` too.

## Faults met here
| Symptom | Cause | Fix |
|---|---|---|
| Cloth looks like camouflage | noise too fine or too contrasty | `scale` about .0075, `noise` .6, close colour steps |
| Hair speckled from behind | noise used as hair | `wrap` with drawn side and back strands |
| Gold band has a gap or a ball at the side | front half and back ring at different heights or thickness | give `rings` the drawn end rows, small `ringt` |
| Solid gold block on the side of a bracer | mask pushed through the full depth | `y1` = the limb's own centre line, as a function |
| Front and back halves of a band do not meet | front half ends where the drawing ends | `ext=(left,right)` runs the ring forward to meet it, `bars` bridge the side the picture cannot show |
| Thin crown spikes look like a knob from the side | wide flat lock seen end-on | round, tapered lock swept back (`lock` wrapper in `head.py`) |
| Small trim vanished after moving a limb | the limb moved over it | move the trim with the same function |
| Hem looks like stairs | outline traced from raw pixels | blur the mask slightly before tracing |
| Grey patch on gold | pale floor counted as gold | require r-b > 18 |
| Coat edge floats off the thigh from the side | depth guessed | compute it from the leg's own ellipse (`hug`) |
| Strange spikes sticking out | even-thickness ink at sharp corners | `outline(..., even=False)` |
| Skin shows through collar or shoulders | reused neck is wider than the new collar | pinch and trim the neck |
| GLB too big for the web page | PNG textures | `"image": "JPEG"` in the export config (45 MB -> 30 MB) |

Tell the user that sides and back are invented, and that the model keeps the drawn pose.

## Changing the pose afterwards ("stand straight like the other one")
A posed picture can be rebuilt in a neutral stance without starting over; `references/posed/pose.py` is a worked example. Set
`POSE=stand` for both `cape.py` and `build.py` (run `prep.py` first); without it the drawn pose is built.
1. Render the target character and this one on the same grid (front, side, back) and read off foot, knee, wrist and shoulder columns.
2. Model every limb where it was drawn, then `K.move(part, fn)` with a small table of [picture row, shift]. Smooth the table, because a
   sharp corner in it shows as a kink. Use `rest=True` in the material so the drawing stays glued on. Move armour with the same function
   as its limb.
3. Trousers are one mesh: blend the left and right shift across the crotch line. Level a dropped shoulder by lifting that side of the
   chest, sash, strap and collar together with the arm.
4. Feet drawn at different angles: pose one, then `K.mirror` it, soles and gold included.
5. **Cloth blown by wind cannot be squashed into hanging cloth.** Its folds turn into torn scraps on the thigh. Give the cape and front
   panels new hanging outlines and draw their folds, keeping the picture only near the belt.
6. Paint coloured trim into the panel's drawing. Trim made from the mesh `edge` attribute gets saw-tooth edges on curved panels.
7. Remove bits meant only for the drawn pose (a flying sash end), then rerun the hand clearance check: arms brought down come closer.
Outline overlap with the original picture no longer means anything after this; compare stance with the target character instead.

# character.json

One file describes a character; `scripts/run.py` turns it into a model. Working example: `references/sample/`.
All positions are **pixels read off the sheet** (use the gridded pictures from `measure.py`). Paths are relative to the file.

## Top level
| Key | Meaning |
|---|---|
| `sheet`, `height_m` | the picture; real height in metres |
| `views` | `front` (required), `side`, `back`: `{"box":[x0,y0,x1,y1],"head":row,"foot":row,"cx":col}`. `box` holds that figure only, no captions or arrows. `cx` = body centre column (for the side view, the column of the body's mid-depth). Side also takes `"facing":"left"`. A view may have its own `"sheet"`, `"bg"` colour and `"thr"` |
| `thr` | how different from the background a pixel must be (default 24) |
| `face_paint` | measurements for `paint_face.py` (listed at the top of that script); writes six faces to `faces/` |
| `parts` | list, below |

## Part
One part = one mesh with its own ink line: Head, Neck, Shirt, Trousers, Arms, Shoes, Hair, Belt... No `_` in names.
| Key | Meaning |
|---|---|
| `colors` | every base and shade colour of this part. A sheet pixel belongs to the part with the nearest colour |
| `rows` | front-view rows [top, bottom] where its pixels may be; separates skin of face, arms and legs |
| `boxes` | optional per-view window `{"side":[x0,y0,x1,y1]}` when colour and rows are not enough |
| `shapes` | solids, joined in order |
| `ink` | line width in px (default 0.09% of height); 0 = none |
| `tris`, `bake`, `voxel` | triangle budget, texture size, grid size. Leave out at first |
| `flat` | true = plain first colour, ignore the drawing |
| `relax` | smoothing passes (default 6) |
| `edge` | px trimmed off the drawn border before projecting (default `edge_px`, 1.4). 2-3 for cloth, about 1.3 for thin hair |
| `pure`, `lines` | keep only texture pixels within this colour distance (35-45) of `colors`; `lines` = drawn line colours, allowed only well inside. Stops page, skin and eyes leaking into hair or cloth |
| `ramp` | `[[brightness, "#hex"],...]` dark to light: recolours the drawn shading with this part's own colours. Very good for hair |
| `source` | take one view's texture from a bigger drawing on the sheet: `{"front":{"box":[x0,y0,x1,y1],"x":[[big col, view col],[..]],"row":[[big row, view row],[..]]}}` |
| `fit` | `["back"]` stretches the back drawing row by row onto the front outline, when the two stances differ (legs, shoes) |
| `sym` | true = use the image-left half of the drawing on both sides |
| `turn` | degrees the foot points outward (same number as the shapes' `yaw`); pictures then follow the foot, not the body |
| `drawn` | your own redrawn picture for a view instead of the sheet's pixels: `{"side":{"file":"shoe_side.png","cols":[c0,c1],"rows":[r0,r1]},"front":{...},"back":{...}}`. Side `cols` are sheet columns. For a part with `turn`, front and back `cols` are px from the foot's centre line. See `references/example/draw_shoe.py` |
| `face` | Head only: `{"window":[x0,y0,x1,y1],"images":{"neutral":"faces/face_neutral.png",...}}`; window same as `face_paint.window` |
| `nose` | `{"row","depth","width","height"}` in px |

## Shapes
Common: `"mirror":true` (add the other side), `"blend"` (softness of the join in px, default 4), `"op":"cut"` (carve away).
`"yaw":deg` turns a shape about its own vertical axis (positive = the image-left foot points outward; negative for the image-right foot; check in the back view that toes show on the OUTER side).
- **plane** (with `"op":"cut"`): `"center"`, `"tilt":deg`; removes everything above a plane that drops toward the front, e.g. a slanted collar.
- **loft**: stacked cross-sections, for torsos, trousers, skirts, sleeves, shoes, head.
  `"rows":[[row, front xl, front xr, side front-edge col, side back-edge col],...]`, or `"auto":[row0,row1]` to read the
  widths and depths from the part's own pixels, with `"which":"left"` for one of a pair (then `mirror`).
  `p` 2 = ellipse, 2.6 = boxier. `sm` smooths along the height. `"hollow":{"wall":4,"open":"bottom|top|both","depth":20}`.
  Auto is wrong where something covers the part, such as an arm over the shirt in the side view: give `rows` there, or
  `"depth":[[row, side front col, side back col],...]` with auto widths.
- **limb**: `"points":[[front col, side col, row, radius],...]`; arms, fingers, straps, ponytails, horns, tails.
- **ball**: `"center":[front col, side col, row],"radii":[x,y,z]`; skull, hands, buns, buttons.

## Hair
A part with `"cap":{"center":[front col, side col, row],"radii":[x,y,z],"drop":px}` (skull ellipsoid, slightly bigger than the
head) and `"locks"`: `{"view":"front|side|back","pts":[[col,row],...3-4 points root to tip],"width":px,"push":px,"mirror":true}`.
Side locks are always made on both sides. `push` lifts the lock off the skull, `peak` 0-1 sets where it is widest,
`offset` makes copies shifted in depth. `root` (negative, e.g. -7) buries the start inside the skull. `thick` is thickness/width
(0.4 for outline spikes), `sharp` 1.1 gives a pointed tip (default 1.75, leaf shaped), `"single":true` stops the automatic mirroring of a side lock.
Tips that flick up: put the third point below the straight line from root to tip. Give outline spikes different `offset`s (-12..12), or they
all end on one plane and look like a stack of rings from the side. Add `shapes` for solid masses (bob, long back hair, bun) and a `cut` to clear the face.
Spiky hair needs 30-70 locks; a bob needs a loft plus about 10.

## No side view
Leave out `side` and `back`. The second-axis column then becomes *depth in px*, 0 = body centre, positive = toward the
viewer. Auto lofts use `"depth_ratio"` (depth/width: torso .6, limbs .9, head 1.1) and `"yc"`.
The back reuses the front drawing, so give hair and logos a look from behind, and tell the user those parts are guesses.

# Symptom, cause, fix

These all came up while building the example character.

## Shape
| Symptom | Cause | Fix |
|---|---|---|
| Horizontal bands on legs | noisy row measurements | median then Hanning smooth each column; keep less smoothing near cuffs |
| Shelf at the crotch | hard switch from pelvis to legs | cross-fade the two volumes over ~20 rows with smoothstep |
| Back of skull or toe sliced flat | grid box too small | enlarge the `Grid`; leave 5+ px margin |
| Holes in cuffs or collar | wall thinner than 2-3 voxels | thicken the wall or use a finer grid |
| Jagged hem or collar rim | thin cut edge at voxel size | extra Smooth modifier limited to a rim vertex group |
| Chest pokes through shirt | body and cloth share a surface | inset the body 3-4 px under cloth, or delete hidden body |
| Stray curve on the shirt back | neck cut runs down through the body to the back wall | limit the cut's depth along its own axis |
| Shoe looks short and flat | toe height tapered to the sole | keep the toe box ~10 px high; check length in profile and width in front |
| Floating specks | leftover field fragments | `to_mesh` already drops components under 2% |
| Mirrored part turns black | negative scale flips normals | call `flip_normals()` after mirroring |

## Shading and texture
| Symptom | Cause | Fix |
|---|---|---|
| Dotted, staircase shadow edges | mask enlarged with a sharp resize filter | bilinear upsample, blur, then threshold in the shader |
| Smeared streaks under arms | mask filled from pixels hidden by the arm | fade filled areas to a blurred guess |
| Stripes at the collar | skin pixels leaking into the cloth mask | dilate the skin mask less near the neck |
| Visible seam where views meet | colours blended after thresholding | blend masks by normal^3, threshold last |
| Folds too dark and heavy | threshold step too narrow | widen it to about .12-.95 of the mask |
| Fingers have no creases | skin lines are brown, so a black-line test misses them | raise the line cut-off for hands only |
| Huge cheek shadow in profile | front-drawn face shading stretches on the sides | keep drawn face shadows near the middle of the face |
| Black specks between fingers | ink hull shows in crevices | vertex group that fades ink thickness where rays hit nearby skin |
| Black blot in the fist | background seen through the fist in the reference | detect the gap and paint it as soft shade |
| Colours look washed out | AgX/Filmic view transform | `view_transform = 'Standard'` |
| Ink missing or whole part black | hull normals or culling wrong | Solidify with flipped normals, offset 1, backface culling on |
| Ink spikes on hair or laces | even offset on sharp tips | `outline(ob, px, even=False)` |
| Ink baked into the texture | hull present during bake | remove the modifier for the bake (`export_glb.py` does) |

## Hair
| Symptom | Cause | Fix |
|---|---|---|
| Dark blob over ear or cheek | a back lock wraps forward | ray-cast from the camera to find the lock's index, re-path it |
| Helmet look | locks same width, ends aligned | vary width and length; push outer spikes off the shell |
| Jumble of lock ends seen from the side | overlapping roots each get their own ink and texture | voxel-remesh into one surface, then project the drawn strands |
| Pixelated tips after remesh | voxel too coarse | about 0.2 px voxels, 5-7 smoothing steps |
| Nape too light | tones scaled separately per view | use the same absolute dark/light levels for all views |
| Scalp visible | gaps between locks | dark inner cap at ~92% of the shell |

## Export and viewer
| Symptom | Cause | Fix |
|---|---|---|
| Expression picker does nothing | GLB exported as emissive, so `material.map` is null | convert to `KHR_materials_unlit` (`unlit.py`) after *every* export |
| Expression is upside down | glTF UV convention | `texture.flipY = false`, sRGB colour space |
| Model grey in viewer | procedural nodes not baked | add the part to `bake` in the config |
| Hosted viewer has no textures | page policy blocks `fetch` on blob: URLs | disable `createImageBitmap` so the loader uses `<img>` (template does) |

## Working habits
- Build by script, from scratch, every time. A full rebuild took about 3 minutes and any number could be changed safely.
- Give commands that may read input `</dev/null`; a stray `cat` once hung a whole run.
- `grep` returning 1 at the end of a script can simply mean "no errors found".

## From the third character (white hair, black clothes, dark page)
| Symptom | Cause | Fix |
|---|---|---|
| Trousers claim the gap between the legs | dark cloth on a dark gradient page | `figmask.py` now uses a background per row; raise `thr` to about 24, widen boxes so both box edges are bare page |
| Two white parts (hair, shoes, zipper) come out patchy | they compete for the same colours | give every part `rows`/`boxes`; pixels are only shared among parts allowed there |
| Hair looks like brown chrome | skin, eyes and page leaked into the texture | `pure` + `lines` + `ramp`; take the front from the head close-up with `source` |
| Skin patch on the trousers beside the hand | the hand was filled in as a hole of the trousers | fixed in `prep.py`: pixels of other parts are never filled |
| Mirrored leg does not match | the drawn stance is not symmetric | two lofts with `which` left and right, one shoe part per foot |
| Back of the shoe is a grey smear | the heel is tiny on the sheet and drawn at an angle | redraw it: `drawn` with side, front and back pictures |
| Heels stick out from under the trousers | feet turned inward (`yaw` sign) | toes must show on the outer side in the back view |
| Two versions of a panel show through each other | slow blend between line-art pictures | `drawn` + `turn` switches sharply; make lines meet at the edges |
| Shoe panels smeared | foot points outward but the side drawing is projected straight | `yaw` on the shapes and `turn` on the part |
| Ledge or gap at the hips | legs start where the hip loft ends, or are wider | overlap by about 8 px, hip as wide as the legs, `blend` 1.5 |
| Specks in hair only after export | folded UV patches overlap | `angle_limit=.8` in `export_glb.py` (a bigger texture does not help) |
| Tiny dark flecks on small parts after export | thin triangles from decimation sample a neighbouring line | give that part more `tris` or a 4096 `bake`; look close up after export (not fully solved) |
| Ears or neck blotchy | too few pixels to project | `flat` with a mid skin tone |
Test one part alone (delete the others from a copy of model.blend) when chasing an export fault: far faster than the full run.

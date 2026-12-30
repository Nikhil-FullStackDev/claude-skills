# Worked example: young man, T-shirt, trousers, sneakers

Source of a finished model, kept for its techniques. Every number belongs to one 1312x1199 sheet, which is not included,
so this will not run for another character as it stands (`REF_PNG` must point at the sheet).

| File | Look here for |
|---|---|
| `build_geo.py` | sleeves, hollow hems, collar, fists (`build_arm`), head bumps, ears, shoes with laces |
| `rowdata.py` | reading leg silhouettes from the sheet |
| `hair.py` | `lift` (view pixels onto the skull shell), `lock` (tapered lens section), lock tables, inner cap |
| `paint.py` | `masks` (cel shadows from the sheet), `Canvas` (vector drawing), `face` (six expressions) |
| `arm_ref.py` | warping an arm/hand detail sheet onto the model's outline (system Python, run before `build.py`) |
| `hair_ref.py` | lifting drawn strands and highlights off the sheet (system Python, run before `build.py`) |
| `build.py` | `relief`, `proj` (three-view projection then threshold), outline widths, face UVs |

Measured silhouette overlap (IoU) with the sheet: front 0.96, side 0.95, back 0.80 (the sheet's back view has a narrower
stance than its front). Known weak points: hair outline from the front and side, narrow strands at the crown, fingers less separated than drawn in profile, hair
clumps at the sides and back.

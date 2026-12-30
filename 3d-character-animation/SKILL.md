---
name: 3d-character-animation
description: Animate a rigged 3D character in Blender - write fight moves, kicks, punches and gestures from a description, copy the motion of a video clip onto a model, or find and repair what is wrong with an existing animation (shaking, robotic or choppy movement, sliding feet, limbs bent or passing through each other, head wobbling on the neck, eyes looking away from the target, cape or coat cutting through the body). Works on any humanoid rig (Mixamo, Rigify, custom) in .blend, .glb or .fbx through headless Blender Python, with automatic motion checks, repairs and contact sheets from all sides. Use this whenever the user wants a 3D model to move, asks for a walk, fight, punch, kick or dance animation, says "make it move like this video", "copy this motion", "rig and animate", or complains that a 3D animation looks stiff, shaky, unnatural or impossible, even if they do not mention Blender.
---

# 3D character animation

Two things make an animation look right: **each strike or step has a cause** (weight, hips, wind-up, return), and **nothing happens that a body
cannot do**. Single pictures and joint scores show neither. So work in a loop: make the motion, run the checker, look from four sides, repair one kind of fault, repeat.

## Setup
- Blender 5.x (on Windows usually `C:\Program Files\Blender Foundation\Blender 5.x\blender.exe`, not on PATH). System Python with numpy, scipy, opencv. `lift.py` also
  needs torch; `clip.py` needs ffmpeg. Ask before installing or downloading anything.
- Run Blender as `blender -b FILE --python X.py -- ARGS </dev/null 2>&1 | grep -A9 "Trace\|Error"`. A Python error does not change its exit code.
- `python scripts/selftest.py BLENDER_EXE WORKDIR` tries every tool on a jointed dummy in under two minutes. Run it once on a new computer.
- No character yet? `bl_testrig.py` makes the dummy. No rig on the character? See "Rigging" below.

## Pick the way in
| The user has | Do |
|---|---|
| a description ("jab, cross, then a kick") | A. Write a plan, `author.py` |
| a video to copy | B. Mark joints, `lift.py`; read `references/from_clip.md` first |
| an animation that looks wrong | C. `check.py`, then `repair.py` |

All three work on one neutral file (`.npz`: turn of every bone per frame), so checks, repairs and views are the same for any rig:
```
blender -b hero.blend --python scripts/bl_sample.py -- hero.npz                    # rig + its motion (or its rest pose); --import file.glb|.fbx, --map names.json
python scripts/check.py motion.npz                                                 # faults with frame numbers
python scripts/repair.py motion.npz fixed.npz --twitch --neck --feet --gaze auto   # one kind at a time
blender -b hero.blend --python scripts/bl_views.py -- views --npz fixed.npz --frames 10,12,14 --az 0,90,180,-90
python scripts/sheet.py views sheet.png --cols 2                                   # then OPEN sheet.png and look
blender -b hero.blend --python scripts/bl_apply.py -- fixed.npz out.blend --glb out.glb
```
If bones are not recognised, the tools say which; give `--map` a file such as `{"handL": "Wrist_L"}`. L and R are always the character's own sides.

## A. From a description
1. Sample the rig. Write `plan.json`: `{"fps": 24, "length": 104, "do": [["jab", 20], ["cross", 31], ["front_kick", 54]]}`. The number is the frame of the **hit**.
   Ready moves: jab, cross, palm, front_kick, round_kick. Every other move is keys on channels; the channel list is at the top of `author.py`.
2. For a new move write its key moments first, in words: guard, wind-up, hit, return, with the frame of each. Then the channels: hips and feet first, then chest, then hands, gaze last.
   `references/movement.md` has the timing and joint numbers for punches, kicks, spins, jumps and landings.
3. `check.py` should list nothing. Then look at the sheet: checks do not know whether it looks like the move the user meant.

## B. From a clip
Read `references/from_clip.md`. In short: extract frames, read joints from **enlarged gridded** crops into `marks.json`, run `lift.py`, then repair and look beside the clip.
Say at the start what one camera can give: hand-read joints repeat within 5 % of body height for only 92-95 % of joints, and depth, cloth and fingers are not in that number.
So never promise or claim "99 %" without saying what was measured.

## C. Something looks wrong
Users describe what they see, not the cause. Measure first, because the cause is usually one joint further up:

| They say | Usual cause | First step |
|---|---|---|
| legs or thighs shake | the **hips** turn to and fro; two hip marks lie too close together | `check.py`, then `--calm FRAMES:30` |
| robotic, choppy | single-frame twitches, or strikes with a missing frame | `--twitch`; key every frame of a strike |
| head moves about, floats | head placed on its own instead of on a neck of fixed length | `--neck` |
| collar moves with the head | collar weighted to neck or head | weight it to the chest only |
| not looking where he hits | face copied from a low camera, or no aim at all | `--gaze auto`; centre the irises |
| no power | arm only: no elbow behind the shoulder, trunk still, other hand idle | `references/movement.md` |
| leg bent or broken in one frame | a fold guessed in a blurred frame | put knee and shin half way between the neighbours |
| impossible kick | leg on the wrong side in depth, hips not turned | hips lead, knee first, then shin |
| feet slide, float or cross | contact not held; left and right swapped in one frame | `--feet`; check labels round every spin |
| jump looks floaty or bobs | hips do not follow one arc | `--air` |

`references/example_notes.md` ends with a table of about 70 more symptoms with cause and fix. Search it before inventing a repair.

## How to judge
1. **Numbers**: `check.py` prints OK or LOOK. LOOK is a question, not a verdict: open those frames. A foot that steps without lifting is reported as sliding, for example.
2. **All sides**: always look at 0, 90, 180 and -90 deg for every wind-up, hit and landing. The front hides depth, so a punch at the camera, a leg behind the back or a crossed
   landing is invisible there. Users turn the model at once.
3. **Neighbouring frames**: one frame can be perfect and still jump. Look at runs of 5-8 consecutive frames through every strike.
4. **Every part, each time**: after a leg fix look at hands, head, face and cloth in the same frames.
5. **Re-check after each repair** with the same command, and keep the version before it. A repair that clears one line often adds another.
6. A finding you skip stays a fault. In the example an elbow folded flat for one frame stood in the check output for several rounds and was read past; list what you leave and why.
7. You see still pictures only. Say so, and ask the user to judge the flow at full speed.

## Cloth, hands, face, rigging
These depend on the model. Take the method and code from `references/example_notes.md` and `references/example/` (a complete fight with cape, coat, ribbon and jointed hands):
- **Rigging** a sculpted model: joints at the anatomical centres, at most 4 weights per vertex, stiff parts (armour, collar, buckles) on one bone. `rig.py`, `build_anim.py`.
- **Cape and coat**: a grid of bones pulled towards a wanted shape, pushed out of the body last. Fast spins need a hand-made shape; no simulation follows 90 deg a frame. `clothpush.py`, `clothhit.py`.
- **Hands**: real finger joints from the start; swapping a fist for an open hand is a visible cut. Little finger closes first, thumb last and outside. `handpose.py`, `thumbfit.py`, `handaim.py`.
- **Face**: aim the head first (`--gaze`), then switch expressions at the strikes. `facetrack.py`.

## Deliver
- `bl_apply.py` writes the .blend and, with `--glb`, the .glb. Render previews small; render final frames in 3 parallel Blender jobs with every third frame each, in the background.
- Motion blur short (about 0.15 of a frame): more turns a boot into a smear.
- For a clip, make a side-by-side video. For the web, use a viewer with play, scrub, speed and free orbit.
- Tell the user what was wrong, what changed with before and after numbers, and what is still not right. Delete old renders and test files.
- Clips from other people or AI tools can carry watermarks and rights; mention it before the user publishes.

## Files
| File | Use |
|---|---|
| `scripts/motion.py` | the neutral format, finding bones, smoothing, two-bone limbs |
| `scripts/bl_sample.py`, `bl_apply.py` | rig to file and back |
| `scripts/bl_views.py`, `sheet.py` | pictures from any side, contact sheets, with the clip beside them |
| `scripts/check.py`, `strikes.py` | all checks; finds punches and kicks by itself |
| `scripts/repair.py` | twitches, calm parts, neck, feet, jumps, gaze |
| `scripts/author.py` | moves from a plan |
| `scripts/clip.py`, `lift.py` | frames, gridded crops, marks to 3D motion |
| `scripts/bl_testrig.py`, `selftest.py` | dummy and self-test |
| `references/movement.md` | how strikes, kicks, jumps, landings and gaze work, with numbers |
| `references/from_clip.md` | copying a clip step by step |
| `references/example_notes.md`, `references/example/` | full notes and source of the worked fight; its tables hold that one clip's frames |

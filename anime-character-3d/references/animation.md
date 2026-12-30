# Copy the motion of a video onto a finished model

Working source of a complete case (15 s martial-arts clip, coat and cape) is in `references/animation/`. The scripts expect to live in
`anim/` of the project and write to `anim/work/`. Copy the folder, then replace `marks.py`, `heldout.py`, `unseen2.py`, `unseen3.py`, `unseen4.py`, `second.py` (second readings; start with an empty P and FILL), `extra.py` (more frames, and the punch depths), `cape_marks.py`, `head_marks.py` + `head_win.json`, `ribbon_marks.py`, `facemarks.py`, `anglefix.py`, `footyaw.json`, `size.py`, `rest.py`
and the frame numbers in `rig.py` (open hands, sweeps, wind); they hold this one clip's measurements. The rest is general.

## Before starting: agree what "99 %" means
A percentage without a tolerance means nothing, and a request such as "make sure 99 % of the motion is achieved" can keep a job running for hours.
In the first message say what one camera can give: hand-read joints repeat within 5 % of body height (about 9 cm on a 1.8 m person) for only 92-95 % of joints.
The worked example ended at 91.9 % within 5 % and 99.5 % within 10 % on blind marks, after many rounds. Also ask for what helps most: a second camera
angle, or a sharper clip at a higher frame rate. Cloth, fingers, face and depth are not in the joint score; name them separately.

**When to stop:** once the blind score of the model is about the same as that of the marks themselves, joint work is finished. More rounds move numbers inside
the reading error. Fix what is visibly wrong, deliver, state the limit once, and say what would be needed to go further.

## Order
1. `ffmpeg -i clip.mp4 -start_number 0 anim/work/fr/%03d.png`. Look at the whole clip first: which frames are action, which are titles, where is the
   camera cut or orbiting? AI-made clips have inconsistent cameras and backgrounds, so solve motion **relative to the camera**: a fixed viewpoint
   with free zoom and vertical shift per frame.
2. `grid.py`: gridded key-frame sheets. Read 15 joints per key into `marks.py`, plus body yaw, feet on the ground and depth hints (-1 = limb points at
   the camera). Every 2 frames in fast action, 4-20 in slow parts. If a pose-estimation model is already installed use it for a first pass;
   downloading one needs the user's permission. "R" is the character's own right: check it on back views, where it is on image right.
3. `rest.py`: the same joints on the finished model in its rest pose (a straight standing pose skins best).
4. `fit.py`: all frames solved together (torch, about 1 min): reprojection, real bone lengths, hinges, planted feet, smoothness that is weak in fast parts.
   Then `legpath.py A B` and `armpath.py A B` for the fast part (`solve.sh` runs them): a picture gives the place of a knee or hand but not whether it is
   nearer or farther than the joint before it. They choose near/far for the whole strike at once, with joint limits in the body's own frame (Viterbi).
   Fix the body's facing first (`YAWFIX`, read from chest emblem and collar); with a wrong facing every limb choice is wrong too.
5. `dump.py` in Blender, then `rig.py`: bone matrices, weights (at most 4 per vertex), cape and coat panels as small cloth grids of bones that are pulled
   towards the hem seen in the clip. Mark **both hem corners**, not one hem point (`capesheet.py` makes gridded frames, `cape_marks.py` holds them): one point lets the cloth
   collapse into a strip, two corners give its spread, tilt and twist. Decide which corner is on top from the side of the cloth you see (rule in `cape_marks.py`). Let the cloth's
   rest width and length follow the marks (up to about 2.3x wide; drawn capes grow in action shots), pull hard in fast parts, and keep a minimum distance behind the legs at rest.
   If the clip shows two layers (cape from the shoulders, coat tail from the waist) and the model has one sheet, copy its lower part, slightly smaller, and hang it from the pelvis
   (`CoatTail` in `rig.py` and `build_anim.py`). `clothcheck.py` measures the hem against the marks and lists jumps. Look at it from the side as well.
   **Spins:** two hem corners cannot describe cloth that winds round the body. Table `WR` in `rig.py` lists for those frames how far the hem lags behind the back (degrees), the angle it covers,
   its radius and its height; the cape is then laid as a spiral round the trunk and pulled there directly, because the simulation needs several frames and a spin lasts two or three.
   **Ribbons, belts and sashes that fly:** `ribbon_marks.py` holds a middle point and the tip per frame. The band is a curve through root, middle and tip, its slack goes behind the body and a
   travelling wave keeps it alive. If a new thin mesh renders black with a coloured rim, its faces point inwards.
   **Head:** one joint in the middle of the head shows neither nod nor turn. `headsheet.py "FRAMES" prefix` makes enlarged gridded heads (copy `work/headwin.json` to `head_win.json`); read both eyes,
   chin, top of the hair and the middle of the hair outline into `head_marks.py`; `headfit.py` finds turn, nod, tilt and position in the clip's perspective. Eyes and chin alone leave the turn
   open, the hair outline fixes it. Measure the face points of the model (`EYE_*`, `CHIN`, `HC0`, `HA`) and set `HZ` so that calm frames look straight out. Check with `headcmp.py`, `headhold.py` **and `headshake.py`**.
   Never follow such marks frame by frame. They carry a reading error of a pixel or two, and in calm parts they sit several frames apart, so the head twitches at every mark. Single pictures look
   perfect and the user still sees the head shake at once. `steady()` in `headfit.py` draws one smooth path through the marks, strong in calm parts and weak in fast turns. Let `headhold.py STRENGTH`
   choose the strength: in the example smoothing also made hidden marks fit better (0.85 to 0.63 % of body height). `headshake.py` should show no back-and-forth steps in calm parts.
   **Turn of chest, hips and feet:** joints alone leave the turn about the body's own axis nearly open, so a good joint score can hide a chest that faces 20 deg wrong. `facing.py` enlarges the torso
   with a grid; read a mark on the chest and the belt buckle into `facemarks.py`, let `facecheck.py` say how much turn is missing, and enter it in `anglefix.py` (`CHEST`, `PELVIS`).
   `footsolve.py` turns standing feet until ankle to toe points as in the clip (`footyaw.json`); `LIFT` lists steps with the heel off the floor. After any change to the trunk run the head fit again.
   **Loose coat panels:** the cloth solver alone flips them up like a red flag in fast steps. `rig.py` eases their swing into 48 deg off the thigh, keeps the width across the thigh and presses them
   to a raised leg. Check with `flapcheck.py`: nothing over 80 deg.
6. `MODEL=model.blend bash anim/go.sh "[78,110,151]" out.png`: armature, keys, matched camera, and stills beside the clip. One round takes about 30 s, so iterate here.
7. `score.py` (key frames) and a held-out set. Then the full render in the background (`rend_full.py`, then `video.py` for backdrop, shadow and side-by-side), `export.py`, `slim.py`, and `webnormals.py` for the web copy.
   `viewer_animated.html` + `motion.json` add play, scrub, speed and the clip's own camera to the viewer.

   **Head, neck and collar are one unit.** People judge the head by its place in the collar. Compare that region enlarged (`collarcmp.py "FRAMES" out.png 6`, and `neckview.py` for the
   sides and back). `collar.py` holds the shape as two curves, foot on the shoulders and upper rim, measured in chest coordinates on a frontal frame. The whole collar belongs to the chest (`collar` bone = chest).
   Do not let it follow the head: an earlier version did, and the user saw the coat collar wander with every punch. Check that both sheets face the right way (a red lining that renders black is an inside-out sheet) and run `collarcheck.py` over every frame.

## Judge movement, not only poses
A joint score compares stills. This case scored 100 % on its key frames while a leg spun round itself, the steps were jerky and the punches never left
the shoulder; the user saw all three at once. Before showing anything:
- `bash anim/solve.sh` runs solver, rig and all checks and stops at the first error.
- `holdout.py WORKDIR`: hides every 5th key in turn, solves again and scores only the hidden frames (about 8 minutes). Report this number next to the
  fitted one: `score.py` alone only shows that the solver follows the marks. In the example it gave 98.6 % fitted but 85.7 % hidden (99.7 % calm part,
  83.8 % fight), because strikes last 2-3 frames and cannot be guessed from their neighbours. Neither number checks the marks themselves; use
  `blind.py` for that (next point), or an independent pose tracker, whose model must be downloaded with the user's permission.
- `blind.py`: the fairest check of the **finished** motion. It draws random frames without any marks; read the joints again by eye, then score
  the model *and* the old marks against that reading. The second figure is the limit of the method: in the example two readings by the same
  eye agreed within 5 % of body height for only 92-95 % of joints, so no hand-marked clip can prove 99 % at 5 %. Say so, and give the tolerance
  with every percentage. Then average both readings (`second.py`), which also exposes keys that were never marked. Frames used that way no
  longer count as independent; draw new ones for the next check.
- Neither number sees depth, wrong bends or floating feet. In the example the version with folded arms, backward knees and swapped soles scored 98.6 % fitted and
  85.7 % hidden; the corrected one, clearly better to look at, first scored 96.4 % and 84.8 %, and 97.9 % and 85.8 % after the misses were worked through one by one. Use the scores to catch slips, and front plus side pictures to judge.
- **Arms: compare them on their own, over the whole clip.** `MODEL=model.blend bash anim/look.sh "FRAMES"` then `python anim/armcmp.py "FRAMES" out.png 3` shows clip | model |
  model outline on the clip, cropped to the upper body. In a full-body sheet the arms are too small to judge: in the example the user reported wrong arms in a
  version that scored 98.6 %. For every fight frame ask: is the elbow in front or behind, is the fist at the right place on the head or chest, is the hand open?
- **Arms as physics, not as single poses.** `armphys.py` lists elbow bend, hinge direction, forearm twist, wrist bend, steps and there-and-back twitches
  for every frame. `armsmooth.py` (called by `rig.py`) solves each arm for the whole clip at once: stay on the marks, change speed only as fast as
  needed, elbow at most 138 deg, shoulder turn inside its range, hand outside trunk and head. Where the clip hides a joint, delete the mark: a guess there
  is what makes an arm flick. `armzoom.py "FRAMES" out.png 3` draws the model's arm lines and the marks on the clip; use it to find misread marks (follow
  the bracer, not the blur).
- **Cloth against hands and limbs.** `clothhit.py` counts frames where a limb goes through cape, tail or panels. Hands must be obstacles too, and contact must
  be tested between the cloth nodes, always pushing towards the outer side (`clothpush.py`). Look at the number and at `upper.py "FRAMES" out.png 10`.
- **Head: the same, enlarged** (`headcmp.py "FRAMES" out.png`). In the example the joint score was 99 % while the eyes sat 2 % of body height too high and the chin never tucked in; the user saw it at once.
- `angles.py`: direction of every body part against the marks, in degrees. Position errors hide wrong feet: the example had 99 % of joints within 5 % while its left foot pointed 8 deg off (now 4).
- `fullcmp.py "FRAMES" out.png`: whole figure beside the clip, for cape, coat and ribbon.
- A picture that looks unchanged after an edit usually is: the build stopped and the old file was rendered. `look.sh` now stops in that case. Never build and re-rig at the same time.
- `scalecheck.py`: solved body size against the size of the drawn head, per frame. More than 10 % too big means folded arms (see the table).
- `MODEL=model.blend bash anim/kicksee.sh "FRAMES"`: kicks beside the clip and from the side. A leg that flips to the far side for two frames is invisible in front view;
  `motion_check.py` shows it as a foot jump of a metre or more.
- `misses.py` lists every marked joint that is more than 5 % off, with its direction; `markcmp.py "FRAMES" out.png` draws the marks (green) and the finished joints (magenta) on the
  clip. Do this once the big faults are gone: the misses share a few causes (here: softening, foot roll, head limit), and fixing a cause clears many frames. `after.sh` reruns
  everything behind the solver in about a minute.
- After every change that raises the score, look at `motion_check.py` again. Following blurred marks exactly gave +0.5 % and a knee that jumped 86 cm in one frame; easing two
  frames spread it over three. Take the smoother one.
- **Suspect your own marks before the solver.** A weak or jumpy frame in a turn is often a left/right label read the wrong way round, and the score cannot see it because it is
  measured against the same marks. `marksheet.py "FRAMES" out.png x0,y0,x1,y1` shows the marks on enlarged frames: follow each foot and fist over 4-5 frames; a planted foot that
  changes its name is a wrong label. Write the two foot positions down frame by frame: with the right names both paths are smooth, with wrong ones they swap ends. In the example two such frames (`LEGFIX`, `SWAP` in `marks.py`) spoiled a whole sweep and a jump turn. Coat trim, emblem and lapels tell the side.
- `floordepth.py`: depth of feet on the ground from their floor line. The foot whose sole is higher in the picture is farther away; use it for the sign and size of leg hints.
- `faults.py`: hands or forearms inside the body, shins crossing, knees and ankles past their range, and any bone that turns more than 75 degrees in one
  frame, split into spin about its own length (a fault) and change of direction (often a real strike). Look at every frame it names.
- `joint_check.py`: twist of each limb bone against its parent. In calm parts no step should pass about 30 degrees a frame. (Near a fully folded knee the
  number is unreliable; look at the frames.)
- `motion_check.py`: how far each fist gets in front of its shoulder, 0 to 1. A punch must go about .1 -> .85 or more -> .2. Also jerkiness in cm.
- Render **every consecutive frame** of each strike and step beside the clip (`rend.py` + `cmp.py`), and the punches again from the side (`side.py`): a punch
  aimed at the camera looks like nothing in the front view.
- In fast action mark **every** frame. Marking every second frame and blending the rest is what looked choppy.

## Force: where a strike comes from
A strike can match the clip in every frame and still look powerless, because the camera hides depth. Check each one as wind-up, strike, return,
from the side and from above, not only from the camera (`bodyview.py "FRAMES" out.png 4` needs no Blender; `rendside.py` renders the side; `pair.py` shows the front).
- **Punch:** the fist starts at the ribs with the elbow **behind** the shoulder, the hips turn first or together with the fist, the other fist pulls back at the same
  time, then it returns. `force.py` prints it: loaded = fist 5-10 cm in front, elbow 8-15 cm behind, bend over 115 deg; hit = fist 36-50 cm in front, bend under 30.
  Tables `LOAD` and `GUARD` in `armsmooth.py`, hip timing in `PELVIS` of `anglefix.py`.
- **Kick:** leg goes back, heel folds to the thigh, knee leads, shin whips last. `kickfix.py` solves the path of a leg over the whole kick with a knee bend and a side of
  depth per frame. A leg that rises and only then stretches is missing the fold and the knee-first frames.
- **Feet:** give every foot a direction from the clip's ankle and toe (`STEP` in `anglefix.py`): picture angle plus toward or away from the camera, for the standing and the
  tucked foot too. Then roll the boot so the sole faces the way it is drawn (`legroll.py`). Following toe marks alone gave soles turned to the viewer.
- **Stance:** punches at the camera hide the length of the stance, and the solver put both feet under the hips (15-50 cm apart). The floor line tells the real
  length (`stance.py`: 50-110 cm in the example). It costs a little on the front knee, so balance it instead of forcing it.
- **Supporting hand:** "near the floor" reads as floating. `plant.py` puts the open palm flat on the floor and holds it on one spot. It uses the jointed
  hand of `handpose.py` in its floor pose.
- `body.py` checks hips, knees, shins, ankles and sliding feet; `depthread.py` lists which limbs the picture shows shortened.
Expect the joint score to drop a little (97.4 to 95.9 % within 5 % here) while the movement gets clearly better; report both.
All frame tables in these files belong to the example clip. For a new clip empty them and fill them from its own sheets.

## A body that could exist: range, ground, quiet, face
A pose can match the drawing and still be impossible, or tremble. The joint score sees neither. Run these on every version (seconds each; `bash anim/body.sh` solves the body
without cloth in about 25 s, so repeat with that and do the cloth last; `bash anim/full.sh "FRAMES"` then does cloth, build, checks and pictures in about 2 min):
- **`human.py`**: hips, knees, ankles and waist of every frame against human limits (`anatomy.py`), measured in the pelvis: leg lifted at most 130 deg in front, 105 to the side,
  30 behind; thigh turned at most 60 out, 45 in; knee 150; ankle 60. Look at each frame it names. The example went from 184 to 34 joints, the rest a few degrees over.
- **Build the limits into the solve, not only into the check.** Knee side and thigh roll are penalised outside the range (`anatomy.turn` in `rig.py`, `legroll.py`).
- **A limb seen by one camera has two mirror solutions,** near and far, and both fit the picture. The wrong one is usually the impossible one: the raised leg of a spinning kick lay
  behind his back, overhead. Say per frame on which side of the hip ankle (`DY`) and knee (`KD`) are, in `kickfix.py`. A leg that swings through goes knee first, under and then in front of the hip.
- **Hips lead a spinning kick.** Turn pelvis and chest ahead of the leg (`PELVIS`, `CHEST`) and let the standing foot pivot with them (`STAND` in `anglefix.py`).
- **Standing feet must stand.** `slide.py` prints how far each planted foot drifts. In a clip whose camera travels the solve is relative to the camera, so feet seem to glide. `walk.py` holds
  the foot that carries him (`STAND`: first frame, last frame, foot) and gives body **and** camera the same shift, so the picture through the clip camera stays the same. Paving joints on the
  floor (video and viewer) make it visible. End the stance step (`SPAN` in `stance.py`) before the kicking foot leaves the ground.
- **Quiet parts must be quiet.** `shake.py` prints jolts in mm and back-and-forth steps. `calm.py` pins the foot, allows one eased step and smooths hips and knees. A step that
  gives up on some frames makes the leg jump (21 cm in the example, from my own stance step).
- **Do not hide the resting hand.** A fist loaded behind the hip vanishes from view and jumps back; users read it as a dropped hand. Give it a path beside the belt (`PATH` in `armsmooth.py`).
- **Face.** Enlarge the eyes over the whole clip and write a track (`facetrack.py`): open, half shut in the strikes, shut. It makes the half-shut drawing from the open one, `build_anim.py` keys it,
  the viewer follows `face` in motion.json. Check in the clip whether the mouth ever opens before adding a shout.
- When one part changes, look at the others in the same frames (hands, cloak, head, face): `pair.py` before, `vsheet.py` from the finished video.
motion.json needs `f`, `hz`, `walk` (from rig.npz) and `face` (`TRACK`).

## Feet in the air, landings, paired limbs
Users look at the feet of a kick first. `bash anim/feet.sh` solves the body and shows every boot beside the clip in under a minute, without a render.
- **Aim a boot by its sole.** The line from ankle mark to toe mark slopes about 24 deg down inside a boot, so a boot aimed by it sits too flat. Read two things per frame from the enlarged clip
  (`clipfoot.py`): heel to toe along the sole, and where the sole faces. Enter them in `boots.py`, compare with `footview.py`. For a blurred frame give one number, the pointing angle.
- **Keep the ankle human:** pointed 62 deg, pulled up 25 (38 under body weight), tilt 32, turn 30. More turn than that comes from the whole leg (`legroll.py`), not from the ankle.
- **What a kick does with the feet:** the kicking foot stays loose in the fold and sets as the shin whips out; the other foot hangs pointed or tucks under the thigh; in a low sweep the carrying foot stands on the ball with the heel up.
- **Landing out of a spin:** hips, knees and feet turn together. Hips two frames late crossed the legs, which then cleared in one frame. Give the hips a direction per frame (`hips.py`, read from the
  whole legs with `turnsheet.py`) and run `legcross.py`: more than 90 deg between feet and hips means crossed. In the example 139 became 71.
- **Check left and right around every spin.** One frame with swapped names (`SWAP` in `marks.py`) is enough to tangle the legs.
- **Compare paired limbs by girth, not by eye on one view.** The arm drawn further away came out a third thinner. `armbulk.py` widens it to match; do this on the still model, then dump the meshes again and
  write the still .glb again (`restill.py`).
- **Cloth after a change of the hips:** run `clothjump.py`. It lists cloth that leaves its place for one frame and comes back. In a fast landing the coat tail flies out like a skirt; draw that shape (`FL` and `flare` in `rig.py`).
- Final frames need `rend_full.py` (1536 x 1024). `rend.py` makes half-size previews and `video.py` stops on them.

## Hands with fingers
Swapping a sculpted fist for an open hand is a cut, and users see it. Give the hand joints from the start.
- `handbuild.py` makes an anatomical hand (6,700 points, nails, knuckle folds, tendons, fingerless glove) with 23 bones from the base mesh of MakeHuman (the file is marked CC0; it comes with
  the MPFB add-on, if the user has it: do not download it without asking). Result: `hands.npz` + `hand.png`, both in the example. `bash anim/hand.sh` shows it in every pose without the character.
- `handpose.py`: poses (fist, loose, relax, open, push, blade, floor) as joint angles, a timeline per hand read from the enlarged clip (`cliphand.py`), little finger closing first (`LAG`). Allow 4-6 frames to close.
- `handaim.py`: which way the palm looks, per key frame. Hip fist = palm up, punch = palm down, and half of that turn belongs to the forearm. Interpolate through "thumb up", never the other way round.
- **Hand on the floor:** tented, not flat: heel of the hand higher than the fingers (22 deg), wrist bent back 62 deg at most, fingers in line with the forearm's lean.
- Keep the total under 256 joints (uint8 in the .glb).

- **Fingers through fingers.** The eye finds a thumb inside an index finger at once. `thumbfit.py` treats every finger bone as a capsule as thick as the mesh, solves the thumb so it lies
  *outside* across index and middle finger, and `report()` lists what overlaps in mm. Check the poses **and** every frame of the timeline: `report(track(side, frame))`. The thumb closes last and opens first.
- **Key a raised palm on every frame.** A palm keyed only at its first and last frame is stored relative to the forearm, and the forearm turns in between: the hand leaned 40 deg outward.
- **A pushing palm is not a relaxed open hand:** fingers straight, together and upright, thumb out to the side, elbow a little lower than the marks of a blurred frame suggest. Own pose (`push`).
- **Forearm foreshortened, fist upright in the clip** = the wrist is cocked back. Turning the forearm cannot show it; give the finger direction too (third entry in `handaim.KEY`). `wristcheck.py` prints what was reached.
- **Same hands on the resting model:** `newhands.py` puts the jointed hand, closed, on the standing model (keep the object names, the rig step looks for them) and `savehands.py` writes .blend and .glb. Palms face the
  thighs with the thumb forward, the glove end tapers into the cuff (`handpose.cuff`), and a small dark core closes the daylight between thumb and index finger.
- `closeup.py "FRAMES" handR 40 out.png` shows clip and model side by side round any bone; `clipzoom.py` enlarges the clip alone with a pixel grid. Judge hands only at this size.

## Kicks that rise once and fall once
Users compare neighbouring frames: a foot that is higher than in the frame before, on its way down, is a fault even when every single frame fits the clip.
- `kickheight.py rig.npz` prints ankle and toe height over the floor for each kick and every step the wrong way. Aim for none; the last frame before landing may differ by 1-2 cm.
- **Hips bob in the air.** Hand-read hips gave 5 cm up-down-up during a jump, and the whole kick bobbed with them. In the air the hips can only follow one arc. `airpath.py` fits it and moves the camera height with it, so the picture stays.
- **The foot is not a stick on the shin.** In a spinning hook kick the heel leads and the toes trail; a foot stretched in line with the leg left the top of the picture by 20-35 px. Read heel and toe tip from the enlarged clip;
  `footfit.py` solves turn, point and tilt of the ankle for the whole swing at once, inside a human range and changing evenly, and prints the lines for `boots.py`.
- **Arm on the kicking side** counter-swings: elbow back at shoulder height, forearm folded forward. Set load and bend in `armsmooth.py` (`LOAD`, `BENT`), then look at it from the side.

## Every frame from every side: broken legs and limbs through limbs
Do this before calling a fight finished. The clip camera hides faults that anyone turning the model sees at once, and joint scores do not notice them (94.8 % before, 94.7 % after these fixes).
- **Look.** `orbit.py "[(f,a) for f in FRAMES for a in (45,135,225,315)]" anim/work/o 260 2.2`, then `roundsheet.py "FRAMES" prefix 2 12 200`: clip and four sides, 24 frames a sheet. Three Blender runs side by side take about 3 minutes
  for 200 frames. Set `BODYNPZ=anim/work/rig.npz` to hide the cloak; most contacts sit under it. Enlarge doubtful frames (`bodysheet.py`).
- **Measure.** `hinge.py`: thigh, shin, upper arm and forearm that swing out and back within three frames. Over 60 deg looks like a broken limb for one frame. `limbhit.py`: limbs, trunk and every finger joint inside each other;
  aim for 0 frames. `stretch.py` (in Blender): skin pulled or squashed.
- **The chamber of a kick must open on the way.** A blurred frame between a folded and a straight leg tempts you to fold the heel beside the hip because the drawn stub is short. From any other side that is a leg bent sideways.
  Put the shin half way between its two neighbours, the knee angle too (121, 57, 27 deg), and accept that the score of that one blurred frame drops.
- **Hold limbs apart** with `apart.py`: hips, feet and planted hand stay, knee or elbow turns about the line between its ends, a free hand may give a few cm; hip range is part of the solve.
  When limbs run right through each other there is no slope to follow, so it starts from both sides of each knee and keeps the best. List the runs in `WIN`. `aparttest.py` tries it on a finished solve in seconds.

## Rising from a low sweep
- On tiptoe the bulge in the boot is the heel, not the ankle. Read knee, ankle and toe again at 3x or more: old marks were 40 px off.
- `floordepth.py` turns the picture row of a foot on the floor into its true depth. Both feet must come out right, or he stands with one leg far behind.
- Order that looks natural: weight over the turning foot, second foot flat on the floor, hips stay low for 3-4 frames, then both knees push into the next move.
- **Cape over the head like a hood.** After a change of the legs the cloth can flip over the head. Let the top rows swing only 13, 30 and 50 cm from their place on the back (`rein` in `rig.py`); `capehead.py` finds such frames.

## Steady body: head on its neck, still thighs
Users see these at once in motion, while stills and joint scores look fine. `settle.py` fixes them, `steady.py` measures them, `curves.py out.png new.npz old.npz` draws them. **Always look at the curves of thighs, knees and head**: trembling is obvious there and invisible in stills.
- **A head placed from picture marks slides on the shoulders.** In the example its joint wandered up to 13 cm against the chest and the neck changed from 3.6 to 12.3 cm. Give the neck a fixed length and a foot fixed to the chest; take only the *turn* of the head
  and a small, smoothed lean of the neck (14 deg at most) from the clip. The turning point is the base of the skull. Turned about the middle of the skull, the chin and nape still swing across the collar. This costs about 0.5 points of score and is worth it.
- **Shaking thighs come from the hips.** The two hip marks lie so close together that a pixel of error turns the hips by many degrees: they swung 80 deg to and fro in the punches and 50 deg in the last quiet stance, and the knees followed. `legparts.py` splits a wobble into
  hip turn, knee direction and thigh roll. Read the hip turn from the belt buckle instead (table `BUCKLE`: near the middle of the waist = facing us). The real range was -10 to +35 deg.
- A knee chosen from a grid of angles moves in small steps. Smooth its swing about the hip-ankle line afterwards, strongly in quiet parts, and roll the thigh only with its own knee hinge. Resting feet get a high weight, or smoothing makes them rock before a step.
- Waist: chest against hips eases out between 30 and 44 deg. Loose coat panels hang on the thighs, so they calm down by themselves (32 to 4 cm).
- `BODY=1 python anim/rig.py && bash anim/bodychecks.sh` is the quick loop (about 80 s) before the cloth.

## He looks at what he hits
A face copied from the picture looks into the clip's lens. That lens sits low and close (0.55 m in the example), so from any other side he stared 20-35 deg down at the floor, and in the jump kicks 30-60 deg past his own foot. In the clip view nobody notices; in the viewer it is the first thing people see.
- Work out each target from the limb, not from the face: eyes to a point 0.6 m beyond the fist along the arm, or just beyond the foot at the height of the kick. All punches of a series agree within about 10 deg: one opponent. Use one target per series, so the head stays still while the arms work.
- Enter first and last frame, yaw and pitch in `AIM` in `gaze.py`. The face is on the target a moment before the blow and leaves it afterwards; the neck stops at 54 deg against the chest. In between, the downward look is roughly halved.
- `gazecheck.py` prints the angle to the target per strike and the neck turn. It checks against your own `AIM` table, so also look at the strikes from 60, -60 and 90 deg (`orbit.py ... neck`).
- See that the irises are centred in the face picture; then turning the head is enough.
- Bigger neck turns push jaw or nape into a standing collar. `settle.clear` leans the neck away by up to 3 cm; the collar stays still. Check with `collarcheck.py`.

## Smooth, not robotic
- **`pops.py` finds the cause.** It lists joints that turn one way and straight back within one frame. The example had 58 such twitches over 12 deg (one of 70), all reading errors of a single frame, and people called it
  "robotic" although the joint score was 95 %. `depop.py` draws only those frames towards their neighbours. 58 became 9; the score fell by one point. Leave the top of a kick alone (list the frames), or the kick loses height.
- **Hips must not jerk to save a planted foot.** `walk.py` weighs foot slip against the hips' change of speed (`SMOOTH`); `flow.py` prints the path.
- Render with a short motion blur (4th argument of `rend_full.py`, 0.15). At 0.4 the boot turns into a brush stroke.

## Walk round him
The clip camera hides depth, so users who orbit the viewer find faults you never see. Before every delivery run `orbit.py` (0 = front, 90 and -90 = sides) with `osheet.py` on the start, every wind-up,
every kick and every landing. `BODYNPZ=anim/work/body.npz` shows a body-only solve on the finished model without cloth. Found that way in the example:
- **Neck stretched 25 cm at the start of the action.** The still frames before the action kept their old depth while the action had been moved 56 cm; the smoothed head path glided across the jump. Give the still frames the
  first solved pose, depth included.
- **Wind-up only visible in one view.** The fist looked right from the front and never went behind the ear. `PATH` in `armsmooth.py` holds wrist and elbow against the shoulder per frame.
- **Legs trailing far behind in a landing.** Hip-to-ankle length in the picture (cm) gives the knee bend: short means folded under him, not stretched away from the camera. Enter that bend (`kickfix.py`).
- **Arm pointing at the camera.** A short arm in the picture is either stretched towards the lens or bent. `BENT` in `armsmooth.py` says bent.
- **Foot changing shape in a spin.** Give the kicking foot one steady pointing angle for the whole swing (`boots.py`).

## Measure honestly
- Score the **finished rig**, not the solver: error per joint in % of body height, share within 5 % and 10 %.
- Key frames flatter the result, because the solver saw them. Mark 10-20 frames it never saw, **before** looking at the model there, and report that number
  too. In the example an untouched set went from 86.5 % to 90.8 % within 5 % when the last gaps between keys were marked and the arm and trunk faults were fixed.
- Once every action frame is marked there is no gap left to test, and hiding frames only shows how well strikes can be guessed. Lead with the `blind.py` result and its tolerance, then the share of joints within 5 % of the positions marked by eye
  (98.6 % in the example, with joint limits on; 99.3 % without them, with broken ankles: the higher score was the worse animation), and that those marks can themselves be off by a few percent.
- Dense optical flow was tried between keys and was no better than a straight line in fast moves.
- Leave out joints hidden by blur or cloth instead of guessing them. If a test set is later used as keys, it is no longer a test set.
- Never say "99 % of the motion" without saying what was measured. Cloth, fingers and face are not in a joint score.

## Faults met, and causes
| Symptom | Cause and fix |
|---|---|
| A knee keeps its wrong side although the kick step placed it well | A later step solves it again. Print hip-knee after every step; here the stance step still ran 3 frames into the kick |
| Camera keys are missing in the saved .blend | The export removed every action except the body's. Remove only actions without users |
| Stepping foot floats | A tilted toe below the floor lifted the whole ankle, which switched off ground contact, and so on. Judge contact on the solver's ankle, flatten the sole near the floor, cap the lift (7 cm) |
| One foot floats, the other sinks, the floor fix seems to do nothing | The left and right soles were swapped: meshes were named by picture side, bones by the character's own side. Check the sign of x for every left/right pair. `solecheck.py` prints both soles against the floor; in standing frames the lower one must be within 3 cm (it was off by more in 115 of 274 frames, by up to 15 cm, and nothing in the joint score showed it) |
| Whole body sinks or hovers | Lift the ankle that is too low, never the body |
| Limb goes backwards in depth | One camera cannot tell. Add a depth hint for that limb on that key |
| Leg, arm or wrist spins round its own length | The roll was taken frame by frame from the bend direction, which flips when the limb is nearly straight or fully folded. Choose the roll of the whole clip at once: `roll` in `rig.py` (Viterbi over angles: follow the hinge, stay in range, do not spin against the parent) |
| Ankle folds over, sole faces the viewer | Toe marks are the least reliable. Ease the ankle's turn against the shin into about 60 degrees; it costs about 1 % of the score and looks far better |
| Knee bends the wrong way in a high kick | "Knee in front of the hip" is wrong once the leg is raised. Test the sign of thigh x shin along the hip line instead |
| Arm passes through the trunk | Penalise forearm and hand inside an elliptic cylinder round the spine; only depth is free, so the picture still matches |
| Raised open palm leans back | The hand must not just follow the forearm. Give finger and palm directions for those frames (`PALM` in `rig.py`) |
| Limb folded where the clip shows it pointing at or away from the camera | Depth hint interpolated between keys is wrong there; set it per frame (`HINT` in `marks.py`) |
| Arms folded, elbows out and fists too near the body over long stretches, though the joint score is high | The solver made the whole body too big (up to 45 % in jumps) and hid the extra arm length in depth. Tie the size to the drawn head, crown to chin (`SC` in `size.py`), with a strong weight, and take the **amount** of depth of each arm segment from its drawn length: sqrt(1-(drawn/real)^2). The hint only gives the sign |
| Raised open palm seen edge-on | The palm normal of the rest pose was wrong. Print finger and palm direction in the rest pose before setting `PALM` |
| Kicking leg bent although the clip shows it straight | Depth was free, so the knee took up the slack. List the frames with a straight leg (`STRAIGHT` in `legpath.py`) |
| Kicking leg points away from the camera for a frame or two | Near and far cost the same for a straight leg. Give a depth sign for the whole kick (`HINT` in `legpath.py`) |
| Arm vanishes behind him or raised hands drop after smoothing | Softening pulled marked arms off their marks. Switch it off where the arm is clearly visible (`EXACT` in `armpath.py`) |
| Head seems to shake or to float although its own path is smooth | The collar was fixed to the chest while the head slid up to 10 cm inside it. Give collar, neck band and neck a bone that follows the head (`collar.py`, `bone()`); `collarcheck.py` then shows under 2 cm |
| Collar lopsided, wrong side of the lining shows | It was traced from one angled picture. Measure a frontal frame of the clip and build a symmetric open sheet with its own lining, outside and edge colours |
| Emblem and belt right in calm frames, chest too high in punches | Compare the emblem in the clip with the one on the model along the trunk and lower the chest where needed (`CH` in `rig.py`) |
| Head creeps forward and sinks at the end of the clip | The person stands still, but the depth of one camera is free and marks differ by 2-3 px. Track a patch of the picture (`cv2.matchTemplate`); if nothing moves more than 2 px, hold the pose |
| Chin sinks into the collar | Keep the head within a cone round the trunk line: 35 degrees was too tight for ducking and side kicks, 46 worked |
| Foot of a kicking leg twists wrongly in the air | The foot was turned with a frame built from foot and shin, which has no defined roll once the toes point along the shin. In the air use the shortest swing from the rest direction (`rig.py`), and aim the foot again after `legpath.py` moved the leg in depth |
| Kick lands beside the drawn leg | Softening in `legpath.py`. List the frames where the leg is clearly visible (`EXACT`), but leave out unmarked frames and their neighbours |
| Leg jumps in or out in one frame | The frame between has no leg marks, so depth stays put and then snaps. Leave softening on for that frame and the next |
| Legs or arms scissor for one frame in a turn | Left and right swapped in the marks of that frame. Relabel it, set the body's facing (`YAWFIX`), and let the crossing fall where the feet are closest |
| Knee hidden under a coat | Place it along the shin, at right angles to the cuff of the boot |
| Sweeping leg passes in front of the body where the clip has it behind | Depth hint missing. Read it from the floor line (`floordepth.py`) |
| Forearm grazes the chest | Move elbow and hand along the line of sight, eased over about 7 frames. The picture does not change (end of `armpath.py`) |
| Fist beside the head where the clip has it in front of the face | The forearm points up **and** at the camera; the elbow is nearest the camera. Mark the elbow at the centre of the cuff ring and set the reach high (.8 to .9), not half folded |
| Arm hangs down for one frame in the middle of a swing | That key had no arm marks, so the arm took the shortest way. An arm pointing at the camera can still be marked: its cuff ring is the elbow (`ARMFIX`) |
| Arm folded under a cape | Follow the slope of the cloth from the shoulder outwards and mark that. Say it is a guess |
| Head too high, chin lifted | Fighters duck the head between the shoulders. Lower the head mark a few cm (`DUCK`) and forbid the head to tip back behind the neck |
| Punch never extends | Three causes together: flat start in depth lets the arm fold up; smoothing damps a 1-2 frame strike; one camera cannot see depth. Start limbs on the hinted side, smooth arms about 10x less than legs, give fist depth over time (`PUNCH` in `extra.py`) |
| Legs look choppy | Too little smoothing on legs and trunk; keep theirs high and lower only the arms' |
| Body tips away from the camera in jumps, head hides behind the collar | A trunk that looks short was solved as a tilt. Penalise trunk depth lean and let the zoom adapt |
| Head or chest off although limbs fit | Place chest and head at their solved joints; do not only chain rotations up from the hips |
| Coat flap flips over the belt | Pull panels harder to the thigh-following shape |
| Cape is a narrow strip where the clip shows a wide sheet | Only one hem point is followed. Mark both corners and let the rest width follow |
| Resting cape hangs into or in front of the feet | Goal has no depth behind the legs; raise its minimum, and mark the hem line rather than the longest tips |
| Kicking foot shows its sole where the clip shows a pointed toe | Ankle limit too tight in the air: allow about 88 deg off the ground, 64 deg while standing |
| Standing foot slides in depth when a leg becomes exact | Give knee and shin of that frame a depth hint that keeps the ankle where its neighbours have it |
| Web model is over the size limit | `webnormals.py` stores normals as int8 and UVs as uint16 |
| Cape is a thin rope in side views | Turn its width axis partly towards the camera in those frames |
| Head clips into the collar in a spin | The head's turn table (`HY` in `rig.py`) lags the body's; add an entry for that frame, and `SPIN` in `marks.py` for the body |
| A hidden limb shoots off | Give hidden joints a weak pull to the line between their keys (0.12), not zero |
| Legs cross for one frame | AI clips sometimes swap left and right mid-turn; a skeleton cannot. Put the crossing in the least visible frame and tell the user |
| Fists only | Use the jointed hand (section Hands with fingers) |
| Model file too big for the web | JPEG textures, uint8 weights, int8 normals (web copy only) |
| Score did not change after a fix | The rig step crashed (a pipe to `head` also kills it) and old files were scored. Stop on the first error, never send stderr to /dev/null, and check that the file time of `fit.npz` changed |
| Marks look right one by one, yet the landing is tangled | Left and right were swapped in one key. Write down each foot's picture position over 5 frames: the true labels give two smooth paths. Fix with `SWAP`, then mark the legs in the blurred frames between |
| Chest still faces the camera when the clip already shows the back | A hidden arm and shoulder were guessed. Delete the guessed marks of the hidden side and set the facing (`YAWFIX`) |
| Foot flips over for one frame | Toe depth switched between near and far. Give the side for the whole phase (`FTOE` in `legpath.py`), and smooth the foot more only where it turns over 55 degrees in a frame |
| Boot points the wrong way on a planted back foot | The toe mark sat in the middle of the boot. Mark the ankle at the cuff and the toe at the tip |
| Cape should wrap in front of him for 2-3 frames | Blend the cape goal to the front side in those frames (`fw_` in `rig.py`) and swap its two corner marks when he has turned round |
| Head marks lower than the head you see | The ducking offset (`DUCK`) was added although the head is visible. Mark visible heads directly; leave the head out where the cape hides it |
| Fast kick lands short of the drawn foot | AI clips stretch limbs. The model's leg has one length, so accept the miss and mention it |
| Forearm spins or arm flicks in a turn | Depth guessed frame by frame, or marks guessed under cloth. Solve the whole clip together (`armsmooth.py`), hide those marks |
| Open palm sits too high, forearm upright | The palm turns up at the wrist, so the hand leaves the forearm's line. Solve for the hand's real place; the forearm then points at the camera |
| Shoulder or arm stretches in fast frames | Shoulder joint taken from the picture, up to 18 cm off the chest. Allow about 5 cm across and 2.5 cm in depth |
| Trim tears into strips under a raised arm | Small plates in the armpit shared between chest and arm. Give each plate one bone |
| Arm sticks through the cape | Hands missing from the obstacles, arms switched off in spins, contact only at coarse nodes, or smoothing after the contact step. Clear the body last |
| Cloth is torn long for one frame | Pushes too big per step. Limit them (3-5 cm) and restore thread length after each push |
| Coat panel stands up along a kicking leg | It followed the thigh. Once the thigh is near level, let the panel slip to the inner side and hang down |
| Boots in kicks look flat or stiff although the toe marks fit | They were aimed by the ankle-toe line. Aim by the sole (`boots.py`) |
| Legs cross in a landing and suddenly clear | Hips lag the feet, or one frame has left and right swapped. `legcross.py`, then `hips.py` or `SWAP` |
| Coat tail crumples behind the hips in a landing | Its goal followed the trunk while the hips led. Steer it from the hips and let it flare (`FL` in `rig.py`) |
| One arm looks thinner | Compare mean radius per section; `armbulk.py` |
| Cape cuts through the body in a turn of over 90 deg a frame | No simulation follows that. Use a surface wound round the trunk whose radius grows where a limb is |

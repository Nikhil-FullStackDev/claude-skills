# Copy the motion of a clip

## 1 Look first
`python scripts/clip.py frames clip.mp4 fr`, then `clip.py sheet fr all.png --frames 0,12,24,... --cols 6`. Note: which frames are action, where the camera cuts or travels, how long each strike lasts, where he turns his back.
AI-made clips change the camera, stretch limbs and sometimes swap left and right in a turn. A skeleton cannot follow that: solve relative to the camera and tell the user about frames that cannot match.

Agree what "the same" means. One camera shows no depth; two readings of the same frame by the same eye agree within 5 % of body height for 92-95 % of joints. A second camera angle or a sharper clip helps more than any extra round.

## 2 Mark
`clip.py zoom fr z.png --frames 146,147,148 --box x0,y0,x1,y1 --k 4` gives enlarged frames with a pixel grid. Read from those, never from full-size pictures. Write `marks.json` in the format at the top of `lift.py`.
- Every frame of a strike, kick or spin; every 4-20 frames in quiet parts. Marking every second frame of a strike is what looks choppy.
- R is the character's own right. In back views it is on image right. Coat trim, emblem and lapels tell the side.
- Hidden joint: leave it out. A guess under a cape is what makes an arm flick.
- `yaw`: which way the chest faces. Read it from the chest emblem and belt buckle, not from the shoulders.
- `near`: for each limb part that looks short, does it point at us (1) or away (-1)? Wrong signs give limbs behind the back.
- `floor`: which feet carry. In the picture the foot that stands lower is nearer.
- `clip.py marks fr m.png --marks marks.json --frames ...` draws them back. Follow each foot over 5 frames: correct labels make two smooth paths, swapped ones trade places.

## 3 Solve and repair
```
python scripts/lift.py rig.npz marks.json raw.npz            # prints the picture error and the worst marks
python scripts/repair.py raw.npz m1.npz --twitch --calm 0-60:30,200-240:30 --neck
python scripts/repair.py m1.npz m2.npz --feet --air --gaze auto
python scripts/check.py m2.npz
```
In a test with a known motion (four strikes, marks with 1.5 px of noise, correct near and floor hints) `lift.py` came back within 3-12 cm in depth and all (median per joint), and every strike was found within one frame.
Real marks are worse, so look. Worst marks first: a joint far off its mark is more often a misread mark than a solver fault.
`lift.py` leaves hands in line with the forearm and the face with the chest. Aim both afterwards.

## 4 Compare
`bl_views.py ... --az 0,90,-90` and `sheet.py views s.png --clip fr`. For each strike go through all consecutive frames: is the elbow in front or behind, how high is the fist against the head, which way do sole and knee point?
Then enlarge parts on their own: head and collar, hands, feet. In a full-body picture they are too small to judge.

## 5 Measure honestly
- Score the finished motion on frames that were **not** used as marks, read before looking at the model.
- Give the tolerance with every percentage, and name what is not in it: depth, fingers, cloth, face.
- A higher joint score can be the worse animation. In the worked example joint limits, a fixed neck and calm hips cost 1-4 points, and each made it clearly better.
- Stop when the model scores about as well as the marks themselves. After that fix only what is visibly wrong.

## When the simple solver is not enough
The worked fight went further: near and far chosen for whole strikes at once, boots aimed by the sole, limbs held apart, cape and coat, jointed hands. Notes are in `example_notes.md`, code in `example/`.
Copy that folder to `anim/` in the project and empty its frame tables first; they belong to that clip.

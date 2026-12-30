# full.sh "FRAMES" : rig with cloth, then the number checks beside build and render of these frames; stops at the first error
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; [ -n "$NORIG" ] || python -W ignore anim/rig.py > anim/work/rig.log 2>&1 || { tail -5 anim/work/rig.log; exit 1; }
rm -f anim/work/chk_*.txt; (for c in armphys headshake collarcheck solecheck clothhit flapcheck clothcheck slide shake human score limbhit hinge steady gazecheck; do (timeout 170 python -W ignore anim/$c.py anim/work/rig.npz > anim/work/chk_$c.txt 2>&1) & [ $(jobs -r | wc -l) -ge 3 ] && wait -n; done; wait) &
rm -f anim/work/anim.blend; "$BL" -b output/dark_knight/dark_knight_character.blend --python anim/build_anim.py </dev/null 2>&1 | grep -A9 "Traceback"; [ -f anim/work/anim.blend ] || { echo NO BUILD; exit 1; }
for q in 0 1 2; do "$BL" -b anim/work/anim.blend --python anim/rend.py -- "($1)[$q::3]" 4 anim/work/r </dev/null 2>&1 | grep -A9 Trace & done; wait

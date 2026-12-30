# look.sh "FRAMES" : keys + quick renders of these frames (three at a time)
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"
rm -f anim/work/anim.blend; "$BL" -b output/dark_knight/dark_knight_character.blend --python anim/build_anim.py </dev/null 2>&1 | grep -A9 Trace
[ -f anim/work/anim.blend ] || { echo "BUILD FAILED, nothing rendered"; exit 1; }
for q in 0 1 2; do "$BL" -b anim/work/anim.blend --python anim/rend.py -- "($1)[$q::3]" 4 anim/work/r </dev/null 2>&1 | grep -A9 Trace & done; wait; rm -f anim/work/*.blend1

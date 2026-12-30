set -e; set -o pipefail
# go.sh "FRAMES" OUT.png  : rig, keys, render, compare
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; python anim/rig.py || exit 1
"$BL" -b output/dark_knight/dark_knight_character.blend --python anim/build_anim.py </dev/null 2>&1 | { ! grep -A9 "Trace"; }
"$BL" -b anim/work/anim.blend --python anim/rend.py -- "$1" 8 anim/work/r </dev/null 2>&1 | { ! grep -A9 "Trace"; }; python anim/cmp.py "$1" $2

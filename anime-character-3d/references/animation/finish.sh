# finish.sh : all frames in three jobs, then both videos beside the .blend/.glb export, then the web copy. Needs a fresh anim/work/anim.blend (full.sh)
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; O=output/dark_knight/fight/dark_knight_fight; T=${TOOLS:-$HOME/.claude/skills/anime-character-3d/scripts}; W=anim/work; rm -rf $W/full4; mkdir -p $W/full4
for q in 0 1 2; do "$BL" -b $W/anim.blend --python anim/rend_full.py -- "range(0,361)[$q::3]" 8 $W/full4 .15 </dev/null > $W/rf$q.log 2>&1 & done; wait
[ $(ls $W/full4 | wc -l) = 361 ] || { echo "ONLY $(ls $W/full4 | wc -l) FRAMES"; grep -h -A5 "Trace\|Error" $W/rf?.log; exit 1; }
python anim/video.py > $W/video.log 2>&1 & { "$BL" -b $W/anim.blend --python anim/export.py -- "$(pwd -W)/$O" "$(cygpath -m $T)" </dev/null > $W/exp.log 2>&1; python anim/slim.py $O.glb && python anim/webnormals.py $O.glb anim/viewer/character.glb; } & wait
grep -h -A6 "Trace\|Error" $W/video.log $W/exp.log; rm -f output/dark_knight/fight/*.blend1; ls -la --time-style=+%H:%M output/dark_knight/fight anim/viewer/character.glb | awk '{print $5,$6,$7}'

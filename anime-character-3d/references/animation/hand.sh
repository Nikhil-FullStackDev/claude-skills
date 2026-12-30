# hand.sh [poses] : build the hand and show its poses -> anim/work/hand.png
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"; K="$(cygpath -m "$APPDATA")/Blender Foundation/Blender/5.3/extensions/blender_org/mpfb/data"
"$BL" -b --python anim/handbuild.py -- "$K" anim/hands.npz </dev/null 2>&1 | grep -A9 "Trace\|Error\|HAND"; rm -rf anim/work/hd
"$BL" -b --python anim/handlook.py -- anim/hands.npz anim/work/hd ${1:+"$1"} </dev/null 2>&1 | grep -A9 "Trace\|Error"
python -c "
import cv2,numpy as np,glob; d='anim/work/hd/'; n=len(glob.glob(d+'side*.png')); cv2.imwrite('anim/work/hand.png',np.vstack([cv2.imread(d+q+'.png') for q in('back','palm','front')]+[np.hstack([cv2.imread(d+f'side{i}.png') for i in range(n)])]))"

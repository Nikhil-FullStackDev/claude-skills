# kicksee.sh "FRAMES" : front beside the clip (a1.png) and side view (a2.png) of the same frames
BL="/c/Program Files/Blender Foundation/Blender 5.3/blender.exe"
bash anim/look.sh "$1"; python anim/cmp.py "$1" anim/work/a1.png
"$BL" -b anim/work/anim.blend --python anim/side.py -- "$1" 75 anim/work/side </dev/null 2>&1 | grep -A9 Trace
python - "$1" <<'P'
import sys,cv2,numpy as np
T=[]
for f in eval(sys.argv[1]):
    r=cv2.imread(f'anim/work/side/{f:03d}.png',-1).astype(float); al=r[...,3:]/255; b=(r[...,:3]*1.5*al+np.array([200,175,150])*(1-al)).clip(0,255).astype('uint8').copy(); cv2.putText(b,str(f),(6,26),0,.8,(0,0,255),2); T.append(b)
while len(T)%8: T.append(T[0]*0)
cv2.imwrite('anim/work/a2.png',np.vstack([np.hstack(T[k:k+8]) for k in range(0,len(T),8)]))
P

"""Finished video, consecutive frames, clip | model, cut round the figure. python anim/vsheet.py "FRAMES" out.png cols [tile]"""
import sys,cv2,numpy as np
F=eval(sys.argv[1]); C=int(sys.argv[3]); S=int(sys.argv[4]) if len(sys.argv)>4 else 260
v=cv2.VideoCapture('output/dark_knight/fight/fight_side_by_side.mp4'); D={}; i=0
while True:
    ok,a=v.read()
    if not ok: break
    if i in F: D[i]=a
    i+=1
T=[]
for f in F:
    a=D[f]; h=a.shape[0]; w=1152; l,r=a[:,:w],a[:,-w:]; o=[]
    for q in(l,r): q=q[:, (w-h)//2-60:(w+h)//2+60]; o.append(cv2.resize(q,(int(S*q.shape[1]/h),S),interpolation=cv2.INTER_AREA))
    t=np.clip(np.hstack(o).astype(float)*1.25,0,255).astype('uint8'); cv2.putText(t,str(f),(5,22),0,.7,(0,0,255),2); T.append(t)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

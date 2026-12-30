"""Clip | model, whole figure, large. python anim/fullcmp.py "FRAMES" out.png [pairs per row]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from score import pose
F=eval(sys.argv[1]); C=int(sys.argv[3]) if len(sys.argv)>3 else 3; T=[]
for f in F:
    i=cv2.convertScaleAbs(cv2.imread(f'anim/work/fr/{f:03d}.png'),alpha=1.2,beta=12); r=cv2.imread(f'anim/work/r/{f:03d}.png',-1).astype(float); al=r[...,3:]/255; m=(r[...,:3]*1.4*al+np.array([190,170,150])*(1-al)).clip(0,255).astype('uint8')
    q,s=pose(f); c=np.nanmean(q,0); x=int(np.clip(c[0]-190,0,388)); y=int(np.clip(c[1]-200,0,112)); o=np.hstack([i[y:y+400,x:x+380],m[y:y+400,x:x+380]]); o=cv2.resize(o,None,fx=.84,fy=.84,interpolation=cv2.INTER_AREA); cv2.putText(o,str(f),(6,28),0,.9,(0,0,255),2); T.append(o)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

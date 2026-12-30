"""Enlarged clip frames with the marks and their names. python anim/marksheet.py "FRAMES" out.png x0,y0,x1,y1 [cols]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from marks import load,J
M=load(); x0,y0,x1,y1=map(int,sys.argv[3].split(',')); C=int(sys.argv[4]) if len(sys.argv)>4 else 3; k=3; T=[]
for f in eval(sys.argv[1]):
    a=cv2.imread(f'anim/work/fr/{f:03d}.png')[y0:y1,x0:x1]; a=cv2.convertScaleAbs(cv2.resize(a,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC),alpha=1.8,beta=30)
    for x in range(-(-x0//50)*50,x1,50): cv2.line(a,((x-x0)*k,0),((x-x0)*k,9999),(170,170,170),1); cv2.putText(a,str(x),((x-x0)*k+2,12),0,.45,(0,0,255),1)
    for y in range(-(-y0//50)*50,y1,50): cv2.line(a,(0,(y-y0)*k),(9999,(y-y0)*k),(170,170,170),1); cv2.putText(a,str(y),(2,(y-y0)*k-2),0,.45,(0,0,255),1)
    if f in M:
        for j,p in zip(J,M[f]['p']):
            if np.isfinite(p).all(): q=(int((p[0]-x0)*k),int((p[1]-y0)*k)); c=(0,230,0) if j[-1]=='R' else (255,90,0) if j[-1]=='L' else (0,220,255); cv2.circle(a,q,6,c,-1); cv2.circle(a,q,6,(0,0,0),1); cv2.putText(a,j,(q[0]+8,q[1]+5),0,.6,c,2)
    cv2.putText(a,str(f),(8,44),0,1.2,(0,0,255),3); T.append(a)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+C]) for i in range(0,len(T),C)]))

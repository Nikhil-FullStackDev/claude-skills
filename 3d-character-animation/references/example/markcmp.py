"""Clip with marks (green) and the rig's joints (magenta) | model. python anim/markcmp.py "FRAMES" out.png [cols]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from marks import load,J; from score import pose
M=load(); T=[]; C=int(sys.argv[3]) if len(sys.argv)>3 else 4; B=[('SR','ER'),('ER','FR'),('SL','EL'),('EL','FL'),('P','KR'),('KR','AR'),('AR','TR'),('P','KL'),('KL','AL'),('AL','TL'),('H','N'),('N','P')]
for f in eval(sys.argv[1]):
    a=cv2.convertScaleAbs(cv2.imread(f'anim/work/fr/{f:03d}.png'),alpha=1.6,beta=35); R=cv2.imread(f'anim/work/r/{f:03d}.png',-1); R=cv2.resize(R,(768,512),interpolation=cv2.INTER_AREA).astype(float); al=R[...,3:]/255; g=np.clip(R[...,:3]*1.5*al+np.array([200,160,130])*(1-al),0,255).astype('uint8'); p,h=pose(f)
    for q,c in((M[f]['p'] if f in M else p*np.nan,(0,255,0)),(p,(255,0,255))):
        for x,y in B:
            u,v=q[J.index(x)],q[J.index(y)]
            if np.isfinite(u).all() and np.isfinite(v).all(): cv2.line(a,tuple(u.astype(int).tolist()),tuple(v.astype(int).tolist()),c,2,cv2.LINE_AA)
    x0=int(np.clip(p[8][0]-230,0,768-460)); t=np.hstack([a[:,x0:x0+460],g[:,x0:x0+460]]); cv2.putText(t,str(f),(8,34),0,1.1,(0,0,255),3); T.append(t)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

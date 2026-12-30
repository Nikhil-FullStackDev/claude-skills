"""Whole legs of the clip, brightened, with the R/L marks used. python anim/turnsheet.py "FRAMES" out.png cols"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from marks import load,J; M=load(); T=[]
for f in eval(sys.argv[1]):
    a=cv2.imread(f'anim/work/fr/{f:03d}.png').astype(float); a=(255*np.clip(a/np.percentile(a,97),0,1)**.6).astype('uint8')
    if f in M:
        p=np.array(M[f]['p'],float)
        for s,c in(('R',(0,0,255)),('L',(255,120,0))):
            for j in 'KAT':
                q=p[J.index(j+s)]
                if np.isfinite(q).all(): cv2.circle(a,tuple(int(v) for v in q),3,c,-1)
        q=p[[J.index(j+s) for j in 'KAT' for s in 'RL']]; c=np.nanmean(q,0)
    else: c=np.array([384,300.])
    x=int(np.clip(c[0]-150,0,a.shape[1]-300)); y=int(np.clip(c[1]-150,0,a.shape[0]-300)); t=cv2.resize(a[y:y+300,x:x+300],(480,480),interpolation=cv2.INTER_CUBIC); cv2.putText(t,f'{f}{"" if f in M else " no marks"}',(8,30),0,1,(0,255,0),2); T.append(t)
C=int(sys.argv[3])
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

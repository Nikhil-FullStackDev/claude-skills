"""legzoom.py "[frames]" out.png cols [dir] : legs only, clip | model (camera view), cut round the hips and feet, same scale"""
import sys; sys.path.insert(0,'anim'); import cv2,numpy as np; from legcheck import R,pr
F=eval(sys.argv[1]); c=int(sys.argv[3]); D=sys.argv[4] if len(sys.argv)>4 else 'anim/work/full'; T=[]
for f in F:
    P=np.stack([pr(R[s][k])[f] for s in 'RL' for k in 'QNA']); x0,y0=P.min(0)-[60,25]; x1,y1=P.max(0)+[60,50]; w=max(x1-x0,(y1-y0),190); cx,cy=(x0+x1)/2,(y0+y1)/2
    a=cv2.convertScaleAbs(cv2.imread(f'anim/work/fr/{f:03d}.png'),alpha=1.6,beta=30); b=cv2.imread(f'{D}/{f:03d}.png',cv2.IMREAD_UNCHANGED); b=b[:,:,:3] if b.ndim==3 else b; b=cv2.convertScaleAbs(cv2.resize(b,(768,512),interpolation=cv2.INTER_AREA),alpha=1.9,beta=25)
    M=np.float32([[300/w,0,150-cx*300/w],[0,300/w,150-cy*300/w]]); q=np.hstack([cv2.warpAffine(i,M,(300,300),flags=cv2.INTER_CUBIC) for i in (a,b)]); cv2.putText(q,str(f),(6,28),0,1,(0,0,255),2); T.append(q)
while len(T)%c: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+c]) for i in range(0,len(T),c)]))

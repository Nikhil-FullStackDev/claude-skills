"""Legs large, clip | render, from anim/work/r (4 px per px pictures of rend.py). python anim/legsheet.py "FRAMES" out.png cols [tile]"""
import sys,cv2,numpy as np
F=eval(sys.argv[1]); C=int(sys.argv[3]); S=int(sys.argv[4]) if len(sys.argv)>4 else 320; z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']; T=[]
for f in F:
    r=cv2.imread(f'anim/work/r/{f:03d}.png') if __import__('os').path.exists(f'anim/work/r/{f:03d}.png') else cv2.imread(f'anim/work/r/{f:04d}.png'); a=cv2.imread(f'anim/work/fr/{f:03d}.png'); k=r.shape[1]/a.shape[1]; P=[]
    for b in('thighR','thighL','shinR','shinL','footR','footL'): p=G[f,B.index(b)]@np.r_[H[B.index(b)],1]; d=3.5+p[1]; F_=float(z['f'][f]); P.append((384+F_*p[0]/d,float(z['g'][f])-F_*.55/3.5-F_*(p[2]-.55)/d))
    P=np.array(P); c=(P.min(0)+P.max(0))/2; h=(P.max(0)-P.min(0)).max()/2+48; o=[]
    a=(255*np.clip(a/max(np.percentile(a,97),1),0,1)**.7).astype('uint8')
    for im,q in((a,1),(r,k)): M=cv2.getRotationMatrix2D((0,0),0,S/(2*h)/q); M[:,2]=[S/2-c[0]*S/(2*h),S/2-c[1]*S/(2*h)]; o.append(cv2.warpAffine(im,M,(S,S),flags=cv2.INTER_AREA))
    t=np.hstack(o); cv2.putText(t,str(f),(5,24),0,.8,(0,0,255),2); T.append(t)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

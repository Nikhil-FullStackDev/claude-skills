"""Clip above, model below: head to hips with both arms, same window. python anim/upper.py "FRAMES" out.png cols [tile px]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from rest import R; r=dict(R)
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); fo,g=z['f'].astype(float),z['g'].astype(float); H=z['heads']
F=eval(sys.argv[1]); nc=int(sys.argv[3]); TS=int(sys.argv[4]) if len(sys.argv)>4 else 230; A=[]; Bm=[]; BG=np.array([190,170,150.])
for f in F:
    i=B.index('chest'); c=G[f,i,:3,:3]@np.array([0,0,1.42])+G[f,i,:3,3]; d=3.5+c[1]; u=384+fo[f]*c[0]/d; v=g[f]-fo[f]*.55/3.5+fo[f]*(.55-c[2])/d; h=.62*fo[f]/d
    M=cv2.getRotationMatrix2D((0,0),0,1); s=TS/(2*h); M=np.array([[s,0,-(u-h)*s],[0,s,-(v-h)*s]])
    a=cv2.warpAffine(cv2.imread(f'anim/work/fr/{f:03d}.png'),M,(TS,TS),flags=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC); m=cv2.imread(f'anim/work/r/{f:03d}.png',-1)
    if m.shape[1]!=768: m=cv2.resize(m,(768,512),interpolation=cv2.INTER_AREA)
    m=m.astype(np.float32); al=m[...,3:]/255; m=((m[...,:3]*1.35+14)*al+BG*(1-al)).clip(0,255).astype('uint8'); b=cv2.warpAffine(m,M,(TS,TS),flags=cv2.INTER_CUBIC,borderValue=BG.tolist())
    a=cv2.convertScaleAbs(a,alpha=1.25,beta=12); cv2.putText(a,str(f),(4,20),0,.65,(0,255,0),2); a[:,-1]=0; b[:,-1]=0; b[-2:]=255; A.append(a); Bm.append(b)
while len(A)%nc: A.append(A[0]*0); Bm.append(A[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.vstack([np.hstack(A[k:k+nc]),np.hstack(Bm[k:k+nc])]) for k in range(0,len(A),nc)]))

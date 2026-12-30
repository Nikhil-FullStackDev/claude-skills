"""One hand enlarged, clip above model, window on the model's hand. python anim/handzoom.py R|L "FRAMES" out.png cols"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from rest import R; r=dict(R); s=sys.argv[1]
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); fo,g=z['f'].astype(float),z['g'].astype(float); F=eval(sys.argv[2]); nc=int(sys.argv[4]); TS=170; A=[];Q=[]; BG=np.array([190,170,150.])
for f in F:
    i=B.index('hand'+s); c=G[f,i,:3,:3]@np.array(r['F'+s])+G[f,i,:3,3]; d=3.5+c[1]; u=384+fo[f]*c[0]/d; v=g[f]-fo[f]*.55/3.5+fo[f]*(.55-c[2])/d; h=.24*fo[f]/d; k=TS/(2*h); M=np.array([[k,0,-(u-h)*k],[0,k,-(v-h)*k]])
    a=cv2.convertScaleAbs(cv2.warpAffine(cv2.imread(f'anim/work/fr/{f:03d}.png'),M,(TS,TS),flags=cv2.INTER_CUBIC),alpha=1.4,beta=20); m=cv2.imread(f'anim/work/r/{f:03d}.png',-1); m=cv2.resize(m,(768,512),interpolation=cv2.INTER_AREA).astype(np.float32) if m.shape[1]!=768 else m.astype(np.float32); al=m[...,3:]/255
    b=cv2.warpAffine(((m[...,:3]*1.6+22)*al+BG*(1-al)).clip(0,255).astype('uint8'),M,(TS,TS),flags=cv2.INTER_CUBIC,borderValue=BG.tolist()); cv2.putText(a,str(f),(3,16),0,.55,(0,255,0),2); a[:,-1]=0;b[:,-1]=0;b[-2:]=255; A.append(a);Q.append(b)
while len(A)%nc: A.append(A[0]*0);Q.append(A[0]*0)
cv2.imwrite(sys.argv[3],np.vstack([np.vstack([np.hstack(A[k:k+nc]),np.hstack(Q[k:k+nc])]) for k in range(0,len(A),nc)]))

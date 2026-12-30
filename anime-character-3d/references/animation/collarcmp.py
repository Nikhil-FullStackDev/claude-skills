"""Clip above, model below: head, neck and collar enlarged. python anim/collarcmp.py "FRAMES" out.png cols"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim')
F=eval(sys.argv[1]); C=int(sys.argv[3]); z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); fo,g=z['f'],z['g']; J=z['heads'][B.index('head')]; T=[]
for f in F:
    h=G[f,B.index('head')]; p=h[:3,:3]@(J+[0,-.03,-.05])+h[:3,3]; d=3.5+p[1]; u=384+fo[f]*p[0]/d; v=g[f]-fo[f]*.55/3.5+fo[f]*(.55-p[2])/d; s=.52*fo[f]/d; S=300; k=S/s; M=np.float32([[k,0,-(u-s/2)*k],[0,k,-(v-s/2)*k]])
    a=cv2.convertScaleAbs(cv2.imread(f'anim/work/fr/{f:03d}.png'),alpha=1.25,beta=15); r=cv2.imread(f'anim/work/r/{f:03d}.png',-1).astype(float); q=r.shape[1]/768; al=r[...,3:]/255; b=(r[...,:3]*1.5*al+np.array([190,170,150])*(1-al)).clip(0,255).astype('uint8')
    M2=M.copy(); M2[:,:2]/=q; o=np.vstack([cv2.warpAffine(a,M,(S,S),flags=cv2.INTER_CUBIC),cv2.warpAffine(b,M2,(S,S),flags=cv2.INTER_CUBIC)]); cv2.putText(o,str(f),(5,26),0,.8,(0,255,0),2); o[:,-2:]=0; T.append(o)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

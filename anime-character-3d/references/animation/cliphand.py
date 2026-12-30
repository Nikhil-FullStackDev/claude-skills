"""Clip only, enlarged round the hands (window on the model's own hand, so a wrong hand shows as an empty window) or the upper body. python anim/cliphand.py "[(frame,'R'|'L'|'U'),...]" out.png cols [window px] [tile]"""
import sys,cv2,numpy as np; L=eval(sys.argv[1]); C=int(sys.argv[3]); W=int(sys.argv[4]) if len(sys.argv)>4 else 90; S=int(sys.argv[5]) if len(sys.argv)>5 else 220; z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']; T=[]
for f,s in L:
    b='chest' if s=='U' else 'hand'+s; p=G[f,B.index(b)]@np.r_[H[B.index(b)],1]; d=3.5+p[1]; F=float(z['f'][f]); x=384+F*p[0]/d; y=float(z['g'][f])-F*.55/3.5-F*(p[2]-.55)/d-(20 if s=='U' else 0); w=W*(2.2 if s=='U' else 1)
    a=cv2.imread(f'anim/work/fr/{f:03d}.png'); M=np.array([[S/w,0,S/2-x*S/w],[0,S/w,S/2-y*S/w]]); a=cv2.warpAffine(a,M,(S,S),flags=cv2.INTER_CUBIC).astype(float); a=(255*np.clip(a/max(np.percentile(a,97),1),0,1)**.65).astype('uint8'); cv2.putText(a,f'{f}{s}',(4,18),0,.6,(0,255,0),2); a[:,-1]=0; T.append(a)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

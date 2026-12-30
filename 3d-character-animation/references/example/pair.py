"""Whole body, clip | model, same window, brightened. python anim/pair.py "FRAMES" out.png cols [tile] [render folder]"""
import sys,cv2,numpy as np
F=eval(sys.argv[1]); C=int(sys.argv[3]); S=int(sys.argv[4]) if len(sys.argv)>4 else 300; D=sys.argv[5] if len(sys.argv)>5 else 'anim/work/r'; z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads'].astype(float); fo,go=z['f'].astype(float),z['g'].astype(float); T=[]
for f in F:
    P=[]
    for n in('head','footR','footL','handR','handL','pelvis'):
        i=B.index(n); p=G[f,i,:3,:3]@H[i]+G[f,i,:3,3]; d=3.5+p[1]; P.append([384+fo[f]*p[0]/d,go[f]-fo[f]*.55/3.5-fo[f]*(p[2]-.55)/d])
    P=np.array(P); lo,hi=P.min(0),P.max(0); c=(lo+hi)/2; w=max((hi-lo).max()*1.3,fo[f]*1.35/3.5); k=S/w; M=np.float32([[k,0,S/2-c[0]*k],[0,k,S/2-c[1]*k]])
    a=cv2.imread(f'anim/work/fr/{f:03d}.png'); m=cv2.imread(f'{D}/{f:03d}.png',-1); m=cv2.resize(m,(768,512),interpolation=cv2.INTER_AREA).astype(float); al=m[...,3:]/255 if m.shape[2]==4 else 1; m=np.clip(m[...,:3]*al+np.array([190,170,150.])*(1-al),0,255).astype('uint8')
    g=lambda i:np.clip(255*(i/255.)**.6,0,255).astype('uint8'); q=np.hstack([g(cv2.warpAffine(i,M,(S,S),flags=cv2.INTER_CUBIC)) for i in(a,m)]); cv2.putText(q,str(f),(5,26),0,.8,(0,0,255),2); q[:,-2:]=0; T.append(q)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+C]) for i in range(0,len(T),C)]))

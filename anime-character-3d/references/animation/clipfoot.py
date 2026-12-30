"""Boots of the clip alone, very large, with a grid in clip pixels, to read ankle, heel and toe. python anim/clipfoot.py "[(frame,'R'),...]" out.png cols [half window px]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from marks import load,J; M=load()
L=eval(sys.argv[1]); C=int(sys.argv[3]); h=int(sys.argv[4]) if len(sys.argv)>4 else 55; T=[]
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']
for f,s in L:
    q=np.array(M[f]['p'],float)[[J.index('A'+s),J.index('T'+s)]].mean(0) if f in M else np.array([np.nan]*2)
    if np.isnan(q).any(): b=B.index('foot'+s); p=G[f,b]@np.r_[H[b],1]; d=3.5+p[1]; F=float(z['f'][f]); q=np.array([384+F*p[0]/d,float(z['g'][f])-F*.55/3.5-F*(p[2]-.55)/d])
    x,y=q.round().astype(int); a=cv2.copyMakeBorder(cv2.imread(f'anim/work/fr/{f:03d}.png'),h,h,h,h,cv2.BORDER_CONSTANT)[max(y,0):y+2*h,max(x,0):x+2*h].astype(float); a=(255*(np.clip(a/max(np.percentile(a,96),1),0,1))**.6).astype('uint8'); k=320/(2*h); a=cv2.resize(a,(int(a.shape[1]*k),int(a.shape[0]*k)),interpolation=cv2.INTER_CUBIC); o=np.zeros((320,320,3),np.uint8); o[:a.shape[0],:a.shape[1]]=a[:320,:320]
    for v in range((x-h)//20*20+20,x+h,20): cv2.line(o,(int((v-x+h)*k),0),(int((v-x+h)*k),5),(0,255,255),1); cv2.putText(o,str(v),(int((v-x+h)*k)-10,316),0,.33,(0,255,255),1)
    for v in range((y-h)//20*20+20,y+h,20): cv2.line(o,(0,int((v-y+h)*k)),(5,int((v-y+h)*k)),(0,255,255),1); cv2.putText(o,str(v),(6,int((v-y+h)*k)+4),0,.33,(0,255,255),1)
    cv2.putText(o,f'{f}{s}',(120,22),0,.7,(0,255,0),2); T.append(o)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

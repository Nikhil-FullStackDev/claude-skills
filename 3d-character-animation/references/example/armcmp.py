"""Clip | model | outline of the model on the clip, same upper-body window. python anim/armcmp.py "FRAMES" out.png [cols]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from score import pose
F=eval(sys.argv[1]); C=int(sys.argv[3]) if len(sys.argv)>3 else 3; T=[]; S=340
for f in F:
    a=cv2.imread(f'anim/work/fr/{f:03d}.png'); R=cv2.imread(f'anim/work/r/{f:03d}.png',-1); p,h=pose(f); c=(p[1]*.7+p[8]*.3); r=h*.36; m=cv2.getRotationMatrix2D((0,0),0,S/(2*r)); m[:,2]=-(c-r)*S/(2*r)
    b=cv2.convertScaleAbs(cv2.warpAffine(a,m,(S,S)),alpha=1.35,beta=28); k=R.shape[1]/768; mm=m.copy(); mm[:,:2]/=k; q=cv2.warpAffine(R,mm,(S,S),flags=cv2.INTER_AREA).astype(float); al=q[...,3:]/255; g=np.clip(q[...,:3]*1.5*al+np.array([200,160,130])*(1-al),0,255).astype('uint8')
    o=b.copy(); cs,_=cv2.findContours((q[...,3]>128).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,cs,-1,(0,255,0),1); cv2.putText(b,str(f),(8,32),0,1,(0,255,255),2); T.append(np.hstack([b,g,o]))
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

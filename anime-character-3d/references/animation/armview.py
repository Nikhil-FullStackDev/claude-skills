"""Overlay of the finished rig's arms on the clip, upper body enlarged. python anim/armview.py "FRAMES" out.png [cols]   red = right arm, blue = left arm, dots S E F; thin = my marks"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from marks import load,J; from score import pose
F=eval(sys.argv[1]); C=int(sys.argv[3]) if len(sys.argv)>3 else 6; M=load(); T=[]; S=430
for f in F:
    a=cv2.imread(f'anim/work/fr/{f:03d}.png'); p,h=pose(f); c=(p[1]+p[8])/2; r=h*.42; m=cv2.getRotationMatrix2D((0,0),0,S/(2*r)); m[:,2]=-(c-r)*S/(2*r); b=cv2.warpAffine(a,m,(S,S)); b=cv2.convertScaleAbs(b,alpha=1.35,beta=28); n=b.copy(); q=lambda v:tuple(int(x) for x in (v-(c-r))*S/(2*r))
    for ids,col in(((2,3,4),(60,60,255)),((5,6,7),(255,170,40))):
        for u,v in zip(ids,ids[1:]): cv2.line(b,q(p[u]),q(p[v]),col,3,cv2.LINE_AA)
        for u in ids: cv2.circle(b,q(p[u]),6,col,-1,cv2.LINE_AA)
        if f in M:
            for u in ids:
                if M[f]['p'][u,0]==M[f]['p'][u,0]: cv2.circle(b,q(M[f]['p'][u]),9,(0,255,255),1,cv2.LINE_AA)
    cv2.putText(n,str(f),(8,32),0,1,(0,255,255),2); T.append(np.hstack([n,b]))
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

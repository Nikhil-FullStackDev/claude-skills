"""angles.py [frames] : direction of every body part in the picture, model against the marked joints of the clip (deg); parts that point at the camera (short in the picture) are left out"""
import sys,numpy as np; sys.path.insert(0,'anim')
from marks import load,J; from score import pose
K=load(); SEG=[('trunk','P','N'),('uparmR','SR','ER'),('uparmL','SL','EL'),('forearmR','ER','FR'),('forearmL','EL','FL'),('thighR','P','KR'),('thighL','P','KL'),('shinR','KR','AR'),('shinL','KL','AL'),('footR','AR','TR'),('footL','AL','TL'),('shoulders','SR','SL')]
ix={j:i for i,j in enumerate(J)}; T=[]
for f in K:
    q,s=pose(f); m=K[f]['p']
    for n,a,b in SEG:
        u,v=q[ix[b]]-q[ix[a]],m[ix[b]]-m[ix[a]]; lu,lv=np.linalg.norm(u),np.linalg.norm(v)
        if np.isnan(lv) or lv<.05*s: continue
        T.append((n,f,np.degrees(np.arctan2(u[0]*v[1]-u[1]*v[0],u@v)),(lu-lv)/s*100,lv/s*100))
if __name__=='__main__':
    print('part        n median 90%  max | frames over 15 deg: angle error, length error % of height')
    for n,_,_ in SEG:
        t=[x for x in T if x[0]==n]; e=np.abs([x[2] for x in t]); w=sorted([x for x in t if abs(x[2])>15],key=lambda x:-abs(x[2])); print(f'{n:9} {len(t):4} {np.median(e):5.1f} {np.percentile(e,90):5.1f} {e.max():5.0f} |',' '.join(f'{x[1]}:{x[2]:.0f}/{x[3]:.0f}' for x in w[:14]),f'({len(w)})')
    print('frames in the clip without marks:',[f for f in range(62,361) if f not in K])

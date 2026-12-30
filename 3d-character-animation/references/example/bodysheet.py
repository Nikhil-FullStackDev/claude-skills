"""Clip beside orbit pictures from any folder. python anim/bodysheet.py "FRAMES" "(azimuths)" dir out.png [px]"""
import cv2,numpy as np,sys
F,V,D,O=eval(sys.argv[1]),eval(sys.argv[2]),sys.argv[3],sys.argv[4]; S=int(sys.argv[5]) if len(sys.argv)>5 else 330; T=[]
for f in F:
    a=cv2.resize(cv2.imread(f'anim/work/fr/{f:03d}.png')[:,130:640],(S,S)); t=np.hstack([a]+[cv2.resize(cv2.imread(f'{D}/{f:03d}_{v}.png'),(S,S),interpolation=cv2.INTER_AREA) for v in V]); cv2.putText(t,str(f),(5,30),0,1,(0,255,0),2); T.append(t)
cv2.imwrite(O,np.vstack(T))

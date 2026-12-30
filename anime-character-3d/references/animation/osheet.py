"""Clip beside pictures of orbit.py (None = clip camera). python anim/osheet.py "FRAMES" "(None,0,90)" out.png per_row [height]"""
import sys,cv2,numpy as np; F=eval(sys.argv[1]); A=eval(sys.argv[2]); C=int(sys.argv[4]); S=int(sys.argv[5]) if len(sys.argv)>5 else 300; T=[]
for f in F:
    a=cv2.imread(f'anim/work/fr/{f:03d}.png').astype(float); a=(255*np.clip(a/max(np.percentile(a,97),1),0,1)**.75).astype('uint8'); q=[a]+[cv2.imread(f'anim/work/o/{f:03d}_{x}.png') for x in A]; q=[i[:,int(i.shape[1]*.1):int(i.shape[1]*.9)] if i.shape[1]>i.shape[0] else i for i in q]; t=np.hstack([cv2.resize(i,(int(S*i.shape[1]/i.shape[0]),S),interpolation=cv2.INTER_AREA) for i in q]); cv2.putText(t,str(f),(5,28),0,.9,(0,255,0),2); T.append(t)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[3],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

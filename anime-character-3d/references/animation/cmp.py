import cv2,sys,numpy as np
ids=eval(sys.argv[1]); out=sys.argv[2]; T=[]
for f in ids:
    a=cv2.imread(f'anim/work/fr/{f:03d}.png')[:,100:668]; r=cv2.imread(f'anim/work/r/{f:03d}.png',-1)[:,100:668].astype(float); al=r[...,3:]/255; b=(r[...,:3]*al+np.array([185,150,120])*(1-al)).astype('uint8'); t=np.hstack([a,b]); cv2.putText(t,str(f),(6,30),0,1,(0,255,255),2); T.append(cv2.resize(t,None,fx=.7,fy=.7,interpolation=cv2.INTER_AREA))
c=3
while len(T)%c: T.append(T[0]*0)
cv2.imwrite(out,np.vstack([np.hstack(T[k:k+c]) for k in range(0,len(T),c)]))

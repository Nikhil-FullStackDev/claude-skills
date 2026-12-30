"""Head only, enlarged: clip above, model below, same window. python anim/headcmp.py "FRAMES" out.png [cols]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from score import pose
F=eval(sys.argv[1]); C=int(sys.argv[3]) if len(sys.argv)>3 else 10; T=[]
for f in F:
    q,s=pose(f); c=q[0]; h=s*.13; a=cv2.imread(f'anim/work/fr/{f:03d}.png'); r=cv2.imread(f'anim/work/r/{f:03d}.png',-1).astype(float); al=r[...,3:]/255; b=(r[...,:3]*1.4*al+np.array([190,170,150])*(1-al)).clip(0,255).astype('uint8')
    M=np.float32([[95/h,0,95-c[0]*95/h],[0,95/h,95-c[1]*95/h]]); o=[cv2.warpAffine(i,M,(190,190),flags=cv2.INTER_CUBIC) for i in(cv2.convertScaleAbs(a,alpha=1.3,beta=15),b)]
    for i in o: cv2.line(i,(95,0),(95,190),(0,255,255),1); cv2.line(i,(0,95),(190,95),(0,255,255),1)
    cv2.putText(o[0],str(f),(4,20),0,.6,(0,255,0),2); T.append(np.vstack(o+[np.zeros((6,190,3),np.uint8)]))
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

"""Clip beside the orbit pictures. python anim/orbsheet.py "FRAMES" "AZIMUTHS" dir out.png [rows of frames side by side] [size]"""
import sys,cv2,numpy as np; F=eval(sys.argv[1]); A=eval(sys.argv[2]); d=sys.argv[3]; C=int(sys.argv[5]) if len(sys.argv)>5 else 2; S=int(sys.argv[6]) if len(sys.argv)>6 else 300; T=[]
for f in F:
    a=cv2.imread(f'anim/work/fr/{f:03d}.png').astype(float); a=(255*np.clip(a/max(np.percentile(a,97),1),0,1)**.7).astype('uint8'); h,w=a.shape[:2]; a=a[:,max(0,(w-h)//2-40):(w+h)//2+40]; a=cv2.resize(a,(int(S*a.shape[1]/h),S),interpolation=cv2.INTER_AREA); cv2.putText(a,str(f),(5,25),0,.8,(0,255,0),2)
    T.append(np.hstack([a]+[cv2.resize(cv2.imread(f'{d}/{f:03d}_{z}.png'),(S,S),interpolation=cv2.INTER_AREA) for z in A]))
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[4],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

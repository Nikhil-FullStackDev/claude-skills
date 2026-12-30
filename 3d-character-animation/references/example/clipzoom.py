"""Clip only, enlarged round a free point, with a grid in clip pixels. python anim/clipzoom.py "[(frame,x,y),...]" half_window out.png per_row [tile]"""
import sys,cv2,numpy as np
L=eval(sys.argv[1]); w=float(sys.argv[2]); C=int(sys.argv[4]); S=int(sys.argv[5]) if len(sys.argv)>5 else 420; T=[]
for f,x,y in L:
    a=cv2.imread(f'anim/work/fr/{f:03d}.png'); k=S/(2*w); a=cv2.warpAffine(a,np.array([[k,0,S/2-x*k],[0,k,S/2-y*k]]),(S,S),flags=cv2.INTER_CUBIC).astype(float); a=(255*np.clip(a/max(np.percentile(a,96),1),0,1)**.55).astype('uint8')
    for v in range(int(np.ceil((x-w)/20)*20),int(x+w),20): X=int((v-x+w)*k); cv2.line(a,(X,0),(X,S),(200,200,0),1) if v%40==0 else 0; cv2.putText(a,str(v),(X-10,12),0,.36,(0,255,255),1)
    for v in range(int(np.ceil((y-w)/20)*20),int(y+w),20): Y=int((v-y+w)*k); cv2.line(a,(0,Y),(S,Y),(200,200,0),1) if v%40==0 else 0; cv2.putText(a,str(v),(2,Y+4),0,.36,(0,255,255),1)
    cv2.putText(a,str(f),(S-60,S-10),0,.8,(0,255,0),2); a[:,-2:]=255; a[-2:]=255; T.append(a)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[3],np.vstack([np.hstack(T[i:i+C]) for i in range(0,len(T),C)]))

"""Clip frames with a pixel grid, for reading both hem corners of the cape. python anim/capesheet.py "FRAMES" out.png"""
import sys,cv2,numpy as np; T=[]
for f in eval(sys.argv[1]):
    a=cv2.imread(f'anim/work/fr/{f:03d}.png'); a=cv2.convertScaleAbs(a,alpha=1.5,beta=30)[:,84:684]
    for x in range(100,684,100): cv2.line(a,(x-84,0),(x-84,512),(255,255,0),1); cv2.putText(a,str(x),(x-82,12),0,.45,(0,0,255),1)
    for y in range(100,512,100): cv2.line(a,(0,y),(600,y),(255,255,0),1); cv2.putText(a,str(y),(2,y-2),0,.45,(0,0,255),1)
    for x in range(150,684,100): cv2.line(a,(x-84,0),(x-84,512),(200,200,200),1)
    for y in range(50,512,100): cv2.line(a,(0,y),(600,y),(200,200,200),1)
    cv2.putText(a,str(f),(500,40),0,1.1,(0,0,255),3); T.append(a)
while len(T)%4: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+4]) for k in range(0,len(T),4)]))

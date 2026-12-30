"""Every frame from four sides on contact sheets, to look for bent limbs. First orbit.py with azimuths 45,135,225,315, then python anim/roundsheet.py "FRAMES" outprefix [columns] [rows] [px]"""
import sys,cv2,numpy as np
F=eval(sys.argv[1]); C,R,S=[int(sys.argv[k]) if len(sys.argv)>k else d for k,d in((3,3),(4,10),(5,190))]; T=[]
for f in F:
    a=cv2.imread(f'anim/work/fr/{f:03d}.png').astype(float); a=(255*np.clip(a/max(np.percentile(a,97),1),0,1)**.75).astype('uint8'); a=cv2.resize(a[:,130:640],(S,S)); t=np.hstack([a]+[cv2.resize(cv2.imread(f'anim/work/o/{f:03d}_{v}.png'),(S,S),interpolation=cv2.INTER_AREA) for v in(45,135,225,315)]); t=t[:,:]; cv2.putText(t,str(f),(4,22),0,.75,(0,255,0),2); t[:,-3:]=0; T.append(t)
for k in range(0,len(T),C*R):
    q=T[k:k+C*R]; 
    while len(q)%C: q.append(q[0]*0)
    cv2.imwrite(f'{sys.argv[2]}{k//(C*R)}.png',np.vstack([np.hstack(q[i:i+C]) for i in range(0,len(q),C)])); print(sys.argv[2],k//(C*R),F[k],F[min(k+C*R,len(F))-1])

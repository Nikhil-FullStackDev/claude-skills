"""Enlarged heads with a 0-100 grid, for reading eyes, chin and hair top. python anim/headsheet.py "FRAMES" outprefix  (24 a sheet) ; windows go to work/headwin.json"""
import sys,cv2,json,os,numpy as np; sys.path.insert(0,'anim'); from score import pose
F=eval(sys.argv[1]); W={}; p='anim/work/headwin.json'
for k in range(0,len(F),24):
    T=[]
    for f in F[k:k+24]:
        q,s=pose(f); c=q[0]; h=s*.12; x0,y0=c[0]-h,c[1]-h*.9; z=320/(2*h); W[f]=[float(x0),float(y0),float(2*h/100)]
        a=cv2.convertScaleAbs(cv2.imread(f'anim/work/fr/{f:03d}.png'),alpha=1.35,beta=20); a=cv2.warpAffine(a,np.float32([[z,0,-x0*z],[0,z,-y0*z]]),(320,320),flags=cv2.INTER_CUBIC)
        for v in range(10,100,10):
            o=a.copy(); cv2.line(o,(int(v*3.2),0),(int(v*3.2),320),(255,255,0),1); cv2.line(o,(0,int(v*3.2)),(320,int(v*3.2)),(255,255,0),1); a=cv2.addWeighted(a,.4 if v!=50 else 0,o,.6 if v!=50 else 1,0)
        cv2.putText(a,str(f),(4,24),0,.75,(0,0,255),2); cv2.rectangle(a,(0,0),(319,319),(0,0,0),1); T.append(a)
    while len(T)%6: T.append(T[0]*0)
    cv2.imwrite(f'{sys.argv[2]}{k//24}.png',np.vstack([np.hstack(T[i:i+6]) for i in range(0,len(T),6)]))
json.dump(W,open(p,'w')); print(len(F))

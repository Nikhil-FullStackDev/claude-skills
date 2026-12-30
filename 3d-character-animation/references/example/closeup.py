"""Clip and model (orbit.py pictures with azimuth None) enlarged round a bone, same window, grid in clip pixels. python anim/closeup.py "FRAMES" bone half_window_px out.png per_row [tile] [npz]"""
import sys,cv2,numpy as np
F=eval(sys.argv[1]); b=sys.argv[2]; w=float(sys.argv[3]); C=int(sys.argv[5]); S=int(sys.argv[6]) if len(sys.argv)>6 else 300; z=np.load(sys.argv[7] if len(sys.argv)>7 else 'anim/work/rig.npz'); B=[str(q) for q in z['bones']]; H=z['heads']; G=z['G'].astype(float); T=[]
for f in F:
    p=G[f,B.index(b)]@np.r_[H[B.index(b)],1]; d=3.5+p[1]; k=float(z['f'][f]); x=384+k*p[0]/d; y=float(z['g'][f])-k*.55/3.5-k*(p[2]-.55)/d; r=[]
    for i,im in enumerate((cv2.imread(f'anim/work/fr/{f:03d}.png'),cv2.imread(f'anim/work/o/{f:03d}_None.png'))):
        q=im.shape[1]/768.; M=np.array([[S/(2*w*q),0,S/2-x*S/(2*w)],[0,S/(2*w*q),S/2-y*S/(2*w)]]); a=cv2.warpAffine(im,M,(S,S),flags=cv2.INTER_CUBIC,borderValue=(60,60,60)).astype(float); a=(255*np.clip(a/max(np.percentile(a,97),1),0,1)**(.6 if i==0 else .8)).astype('uint8')
        g=20 if w<130 else 40
        for v in np.arange(np.ceil((x-w)/g)*g,x+w,g): X=int((v-x+w)*S/(2*w)); cv2.line(a,(X,0),(X,4),(0,255,255),1); cv2.putText(a,str(int(v)),(X-10,14),0,.32,(0,255,255),1)
        for v in np.arange(np.ceil((y-w)/g)*g,y+w,g): Y=int((v-y+w)*S/(2*w)); cv2.line(a,(0,Y),(4,Y),(0,255,255),1); cv2.putText(a,str(int(v)),(6,Y+3),0,.32,(0,255,255),1)
        r.append(a)
    t=np.hstack(r); cv2.putText(t,str(f),(S-50,24),0,.7,(0,255,0),2); t[:,-2:]=255; T.append(t)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[4],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

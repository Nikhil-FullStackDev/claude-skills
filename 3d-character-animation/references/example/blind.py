"""Blind check of the finished motion: mark random frames again without looking at the model or the old marks, then compare.
python anim/blind.py sheets SEED A B N          -> anim/work/b0.png ... (6 frames a sheet, 3 across, enlarged, gridded, no marks) + blind.json
python anim/blind.py score readings.txt [WIDTH]  -> one line a frame: "163|x,y x,y ..." in the order H N SR ER FR SL EL FL P KR AR TR KL AL TL,
   pixels of the sheet as you saw it (WIDTH = its shown width, full size is 2700), x = joint not visible. Do not score hidden joints.
Prints the model against the new reading, and the old marks against the new reading: the second is the limit of reading by eye."""
import sys,json,random,numpy as np; sys.path.insert(0,'anim')
from score import pose
from marks import load,J
if sys.argv[1]=='sheets':
    import cv2
    from second import P as used
    seed,A,B,N=map(int,sys.argv[2:6]); random.seed(seed); F=sorted(random.sample([f for f in range(A,B+1) if f not in used],N)); W={}
    for s in range(-(-N//6)):
        T=[]
        for f in F[s*6:s*6+6]:
            q,_=pose(f); lo,hi=np.nanmin(q,0),np.nanmax(q,0); c=(lo+hi)/2; h=float(np.clip(max(hi-lo)/2+45,130,200)); n=int(2*h); k=900/n
            x0=int(np.clip(c[0]-h,0,768-2*h))//10*10; y0=max(0,int(np.clip(c[1]-h,0,max(0,512-2*h)))//10*10); W[f]=[x0,y0,k,len(W)%6]
            a=cv2.imread(f'anim/work/fr/{f:03d}.png')[y0:y0+n,x0:x0+n]; a=cv2.resize(cv2.convertScaleAbs(a,alpha=1.6,beta=35),None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)[:900,:900]
            b=np.zeros((900,900,3),np.uint8); b[:a.shape[0],:a.shape[1]]=a
            for v in range(-(-x0//20)*20,x0+n,20): X=int((v-x0)*k); cv2.line(b,(X,0),(X,900),(170,170,170),1)
            for v in range(-(-y0//20)*20,y0+n,20): Y=int((v-y0)*k); cv2.line(b,(0,Y),(900,Y),(170,170,170),1)
            cv2.putText(b,f'#{f}',(760,60),0,1.4,(0,140,0),3); T.append(b)
        while len(T)<6: T.append(np.zeros((900,900,3),np.uint8))
        cv2.imwrite(f'anim/work/b{s}.png',np.vstack([np.hstack(T[:3]),np.hstack(T[3:])]))
    json.dump(W,open('anim/work/blind.json','w')); print(F)
else:
    W=json.load(open('anim/work/blind.json')); z=2700/float(sys.argv[3] if len(sys.argv)>3 else 2700); M=load(); K,D,O=[],[],[]
    for l in open(sys.argv[2]).read().split('\n'):
        if not l.strip(): continue
        f,b=l.split('|'); x0,y0,k,i=W[f.strip()]; p=np.array([[np.nan]*2 if q=='x' else [float(v) for v in q.split(',')] for q in b.split()]); assert len(p)==15,f
        p=(p*z-[900*(i%3),900*(i//3)])/k+[x0,y0]; f=int(f); q,s=pose(f); K.append(f); D.append((q-p)/s*100); O.append((M[f]['p']-p)/s*100 if f in M else p*np.nan); print(f'{f}|'+' '.join('x' if not np.isfinite(v).all() else '%.0f,%.0f'%tuple(v) for v in p))
    for d,t in((D,'model vs blind'),(O,'old marks vs blind')):
        e=np.linalg.norm(np.array(d),axis=-1); v=e[~np.isnan(e)]; print(t,len(v),'median %.1f%% max %.1f%% |'%(np.median(v),v.max()),' '.join('<%d%%: %.1f'%(a,(v<a).mean()*100) for a in(5,7,10)))
        for i in np.argsort(-np.nan_to_num(e).ravel())[:12]: a,b=divmod(i,15); print('   ',K[a],J[b],round(float(e[a,b]),1),np.round(np.array(d)[a,b]).tolist())

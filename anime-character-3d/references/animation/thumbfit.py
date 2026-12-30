"""Closed hands without fingers running through each other: finds the finger spread and the thumb that lies OUTSIDE across the middle bones of index and middle finger. Every finger bone is a capsule as thick as the mesh.
python anim/thumbfit.py -> angles for handpose.POSE and what still overlaps (mm)"""
import sys,numpy as np; sys.path.insert(0,'anim'); import handpose as H; from scipy.optimize import least_squares
g=H.geo(); J={b:g['J'][i].astype(float) for i,b in enumerate(H.BN)}; TIP=g['TIP'].astype(float); V=g['V'].astype(float); W=g['W']; at=lambda T,p:T[0,:3,:3]@p+T[0,:3,3]
SEG={**{f+k:(J[f+k],J[f+str(int(k)+1)] if k!='3' else TIP[i]) for i,f in enumerate(H.F) for k in '123'},'T2':(J['T2'],J['T3']),'T3':(J['T3'],TIP[4])}
def rad(b):
    a,c=SEG[b]; w=W[:,H.BN.index(b)]>.8; q=V[w]; t=np.clip((q-a)@(c-a)/((c-a)@(c-a)),.2,.8); d=np.linalg.norm(q-a-t[:,None]*(c-a),axis=1); return np.median(d[(((q-a)@(c-a)/((c-a)@(c-a)))>.15)&(((q-a)@(c-a)/((c-a)@(c-a)))<.85)])
R={b:rad(b) for b in SEG}
def seg(M,b,n=7):
    a,c=SEG[b]; r=R[b]; l=np.linalg.norm(c-a); end=1-(r*.9/l if b[-1]=='3' else 0); t=np.linspace(0,end,n)[:,None]; return at_(M[b],a+(c-a)*t)
at_=lambda T,P:P@T[0,:3,:3].T+T[0,:3,3]
def over(M,x,y): d=np.linalg.norm(seg(M,x)[:,None]-seg(M,y)[None],axis=-1); return R[x]+R[y]-d.min()
along=lambda m:np.array([max(min(np.linalg.norm(seg(m,'I'+k)-p,axis=1).min()-R['I'+k]-R['T2'] for k in '123'),0) for p in seg(m,'T2')[1:]])      # gap between each point of the thumb's middle bone and the index finger
PAIR=[(a+k,b+m) for a,b in('IM','MR','RP') for k in '23' for m in '23']; TP=[(t,f+k) for t in('T2','T3') for f in 'IMR' for k in '123']
def report(P):
    M=H.fk(P); return {'%s-%s'%q:round(1000*over(M,*q),1) for q in PAIR+TP if over(M,*q)>.0012}
if __name__=='__main__':
    print('radii mm',{k:round(1000*v,1) for k,v in R.items()})
    for nm in('fist','loose'):
        P=H.P_(nm); print(nm,'before',report(P)); M=H.fk(P); at=lambda T,p:T[0,:3,:3]@p+T[0,:3,3]
        def full(x): p=P.copy(); p[[1,5,9,13]]=x[:4]; p[[0,4,8,12]]=x[4:8]; p[16:]=x[8:]; return p
        x0_=np.r_[P[[1,5,9,13]],P[[0,4,8,12]]]; lo,hi=np.array([-25,0,-60,0,0.]),np.array([60,85,80,65,80.])
        def res(x):
            p=full(x); m=H.fk(p); r=[max(over(m,*q)-.0008,0)/.0006 for q in PAIR]+[max(over(m,*q)-.0004,0)/.0005 for q in TP]
            s3=seg(m,'T3'); mid=lambda f,t:at(m[f+'2'],J[f+'2']*(1-t)+J[f+'3']*t); out=lambda f:at(m[f+'2'],J[f+'2']+[0,0,-1.])-at(m[f+'2'],J[f+'2'])
            A=mid('I',.62)+out('I')*(R['I2']+R['T3']); B=mid('M',.62)+out('M')*(R['M2']+R['T3'])
            r+=list((s3[1]-A)/.005)+list((s3[-1]-B)/.0035)
            r+=list(along(m)/.004)      # the thumb lies against the index finger along its whole length: an arch leaves a hole to look through
            return np.r_[r,(x[:8]-x0_)/np.r_[np.full(4,8.),np.full(4,4.)],(x[8:]-[20,40,10,25,35])/60,np.maximum(lo-x[8:],0)/3,np.maximum(x[8:]-hi,0)/3]
        s=min((least_squares(res,np.r_[x0_,t],diff_step=1e-3) for t in((20,20,10,30,30),(40,50,30,20,10),(5,60,0,50,40),(30,70,-30,30,50),(0,40,50,10,60),(-10,40,60,40,60),(-15,20,40,60,60),(20,40,-20,60,40))),key=lambda s:s.cost); q=full(s.x); print('gaps along the thumb mm',(1000*along(H.fk(P))).round(1),'->',(1000*along(H.fk(q))).round(1)); print(nm,[tuple(np.round(q[4*i:4*i+4]).astype(int).tolist()) for i in range(4)]+[tuple(np.round(q[16:]).astype(int).tolist())],'cost %.1f'%s.cost,'left',report(np.round(q)))

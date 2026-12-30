"""Turn, nod, tilt and place of the head for the whole clip from the marked eyes, chin and hair top (head_marks.py). Real perspective of the clip camera; frames with the face
hidden keep the turn read by hand (hy) and follow the trunk. Used by rig.py"""
import numpy as np; from scipy.optimize import least_squares; from scipy.sparse import lil_matrix; from head_marks import load
HZ=.112   # half height of the hair: set so that he looks straight out in the calm frames, as in the clip
# points of the model's head, relative to its joint H (metres): eyes, chin, centre and half axes of the hair
EYE_X,EYE_Y,EYE_Z=.0305,-.072,.018; CHIN=np.array([0,-.062,-.080]); HC0,HA=np.array([-.010,.0,.055]),np.array([.105,.112,HZ]); X0=-.004
def rot(a):   # turn (+ = towards image right), nod (+ = down), tilt (+ = top towards image right)
    c,s=np.cos(a),np.sin(a); o=np.ones(len(a)); z=0*o
    Z=np.stack([c[:,0],-s[:,0],z,s[:,0],c[:,0],z,z,z,o],-1).reshape(-1,3,3); X=np.stack([o,z,z,z,c[:,1],-s[:,1],z,s[:,1],c[:,1]],-1).reshape(-1,3,3); Y=np.stack([c[:,2],z,s[:,2],z,o,z,-s[:,2],z,c[:,2]],-1).reshape(-1,3,3); return Z@X@Y
KS=1.   # overall smoothing; chosen with headhold.py (hidden marks)
def glide(y,w,lam):      # smooth curve through weighted readings: small second differences, lam per frame
    n=len(y); D=np.diff(np.eye(n),2,axis=0); return np.linalg.solve(np.diag(w)+(D.T*lam[1:-1])@D+1e-9*np.eye(n),(w[:,None]*y.reshape(n,-1))).reshape(y.shape)
def steady(fr,x,H,hy,seen):
    """The marks are readings with an error of a pixel or two, and in calm parts they sit six frames apart. Used frame by frame they make the head twitch at every mark. So: one smooth
    path for turn, nod, tilt and place. Frames without marks hardly count; slow parts are smoothed a lot, fast turns little."""
    n=len(fr); sp=np.abs(np.gradient(np.degrees(hy))); k=np.ones(9)/9; sp=np.convolve(np.pad(sp,4,'edge'),k,'valid'); act=np.interp(fr,[62,138,146,308,318,360],[0,0,1,1,0,0]); fast=np.clip(sp/12,0,1)
    dens=np.array([np.abs(np.nonzero(seen)[0]-i).min() for i in range(n)]); w=np.where(seen>0,1.,np.where(act<.5,1e-4,np.where(dens<=2,.02,.12)))
    lam=np.exp(np.log(400)*(1-act)+act*(np.log(6)*(1-fast)+np.log(.6)*fast))*KS
    x=x.copy(); b=np.stack([hy,0*hy,0*hy],1); x[:,:3]=glide(x[:,:3]-b,w,lam)+b; x[:,:3]=glide(x[:,:3],np.ones(n),lam*.12)
    h=H.copy(); h[:,0]+=x[:,3]/10; h[:,2]+=x[:,4]/10; off=glide(h-H,w,lam); h=glide(H+off,np.ones(n),lam*.12); return x,h
def fit(fr,f,g,H,hy,prior,verbose=False):
    """H: joint position from the body solve (n,3), hy: turn in radians by hand, prior: rotations that follow the trunk. Returns R (n,3,3), H (n,3)"""
    n=len(fr); M=load(); ix={int(v):i for i,v in enumerate(fr)}; K=np.array([ix[k] for k in M]); D=np.array(list(M.values())); hz=g-f*.55/3.5; ok=~np.isnan(D[:,:,1]); wt=np.array([1,1,.8,.45])/1.2
    pr=np.stack([hy,np.arcsin(np.clip(-prior[:,2,1]*-1,-1,1)),np.arctan2(-prior[:,2,0],prior[:,2,2])],1); seen=np.zeros(n); seen[K[ok[:,:3].sum(1)>=2]]=1; P0=np.array([[X0-EYE_X,EYE_Y,EYE_Z],[X0+EYE_X,EYE_Y,EYE_Z],CHIN+[X0,0,0]])
    near=np.array([np.abs(np.nonzero(seen)[0]-i).min() for i in range(n)]); sg=np.where(near==0,1.,np.where(near<=2,.6,.25)); u=1.054*(f/f[ix[76]])   # px per tile unit, about the same size of error everywhere
    def proj(p,i): d=3.5+p[...,1]; return np.stack([384+f[i]*p[...,0]/d,hz[i]-f[i]*(p[...,2]-.55)/d],-1)
    def model(x):
        a,h=x[:,:3],H+np.stack([x[:,3],0*x[:,3],x[:,4]],1)/10; R=rot(a); return R,h
    def res(v):
        x=v.reshape(n,5); R,h=model(x); r=[]; q=np.einsum('kij,mj->kmi',R[K],P0)+h[K][:,None]; e=(proj(q,K[:,None])-D[:,:3])/u[K][:,None,None]*wt[None,:3,None]; r.append(np.where(ok[:,:3,None],np.nan_to_num(e),0).ravel())
        c=np.einsum('kij,j->ki',R[K],HC0)+h[K]; c[:,2]+=np.sqrt(((R[K][:,2]*HA)**2).sum(1)); pc=proj(c,K); e=(pc[:,1]-D[:,3,1])/u[K]*wt[3]; r.append(np.where(ok[:,3],np.nan_to_num(e),0)); c0=proj(np.einsum('kij,j->ki',R[K],HC0)+h[K],K)[:,0]; r.append(np.nan_to_num((c0-D[:,3,0])/u[K]*.7))
        da=(x[:,:3]-pr)/np.radians([22,30,30]); da[:,0]/=np.where(sg==1,1,.25)*1.; da*=np.where(sg==1,.6,1.)[:,None]; r.append(da.ravel()); r.append((x[:,3:]/.45).ravel())
        r.append((np.diff(x[:,:3]-np.stack([pr[:,0],0*hy,0*hy],1),axis=0)/np.radians([11,8,8])).ravel()); r.append((np.diff(x[:,:3],2,axis=0)/np.radians([16,9,9])).ravel()); r.append((np.diff(x[:,3:],axis=0)/.14).ravel()); return np.concatenate(r)
    x0=np.concatenate([pr,np.zeros((n,2))],1).ravel(); m=len(res(x0)); k=len(K); S=lil_matrix((m,5*n),dtype=int); o=0
    for a in range(k): S[a*6:(a+1)*6,5*K[a]:5*K[a]+5]=1
    o=6*k
    for q in(0,1):
        for a in range(k): S[o+a,5*K[a]:5*K[a]+5]=1
        o+=k
    for i in range(n):
        S[o+3*i:o+3*i+3,5*i:5*i+3]=1; S[o+3*n+2*i:o+3*n+2*i+2,5*i+3:5*i+5]=1
    o+=5*n
    for i in range(n-1): S[o+3*i:o+3*i+3,5*i:5*i+3]=1; S[o+3*i:o+3*i+3,5*i+5:5*i+8]=1
    o+=3*(n-1)
    for i in range(n-2):
        for d in range(3): S[o+3*i:o+3*i+3,5*(i+d):5*(i+d)+3]=1
    o+=3*(n-2)
    for i in range(n-1): S[o+2*i:o+2*i+2,5*i+3:5*i+5]=1; S[o+2*i:o+2*i+2,5*i+8:5*i+10]=1
    s=least_squares(res,x0,jac_sparsity=S.tocsr(),loss='soft_l1',f_scale=2.,max_nfev=60); x=s.x.reshape(n,5); x,h=steady(fr,x,H,hy,seen); R=rot(x[:,:3])
    e=np.linalg.norm((proj(np.einsum('kij,mj->kmi',R[K],P0)+h[K][:,None],K[:,None])-D[:,:3])/u[K][:,None,None],axis=-1); v=e[~np.isnan(e)]
    print('head: eyes and chin off by median %.2f, 95%% %.2f %% of body height; moved up/down %.1f..%.1f cm'%(np.median(v)*.24,np.percentile(v,95)*.24,x[:,4].min()*10,x[:,4].max()*10))
    if verbose:
        print('   calm frames 64-88 turn/nod/tilt',np.degrees(x[ix[64]:ix[88]+1,:3]).mean(0).round(1))
        for i in np.argsort(-np.nanmax(e,1))[:14]: print('   ',fr[K[i]],np.round(e[i],1),'turn/nod/tilt',np.degrees(x[K[i],:3]).round())
    return R,h,x

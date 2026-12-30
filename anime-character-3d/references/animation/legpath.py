"""Same as armpath, for the legs: near/far choice of knee and ankle with hip and knee limits + continuity, screen position kept.
python legpath.py A B : reads and writes work/fit.npz (run before armpath)"""
import sys,numpy as np; sys.path.insert(0,'anim'); from marks import load
A,B=int(sys.argv[1]),int(sys.argv[2]); z=dict(np.load('anim/work/fit.npz')); X=z['X'].astype(float).copy(); fr=list(z['fr']); N=[str(q) for q in z['N']]; I={n:i for i,n in enumerate(N)}; M=load(); C=np.array([0,-3.5,.55]); nz=lambda v:v/(np.linalg.norm(v)+1e-9)
def roots(p,t,L):
    d=nz(t-C); m=p-C; b=m@d; r=np.sqrt(max(L*L-(m@m-b*b),0)); return [p+nz(C+d*(b+s*r)-p)*L for s in(-1,1)]
def frame(i):
    w=nz(X[i,I['N']]-X[i,I['P']]); r=X[i,I['QR']]-X[i,I['QL']]; r=nz(r-(r@w)*w); return np.stack([r,np.cross(w,r),w])
def limits(d,v):
    o,f,w=d; c=12*max(-f-.55,0)**2*4+10*max(-o-.45,0)**2*4+6*max(w-.75,0)*max(-f,0)*4+3*max(w-.2,0)*max(-f-.1,0)*4
    e=v-(v@d)*d; k=np.linalg.norm(e)
    if k>.12:
        dn=np.array([0,0,-1.]); ax=np.cross(dn,d); sn,cs=np.linalg.norm(ax),dn@d; ref=np.array([0,-1.,0])
        if sn>1e-3: ax/=sn; ref=ref*cs+np.cross(ax,ref)*sn+ax*(ax@ref)*(1-cs)
        th=np.degrees(np.arctan2(np.cross(ref,e/k)@d,ref@(e/k))); c+=min(k,.6)*5*(max(abs(th)-45,0)/45)**2     # 0 = heel goes back, 180 = knee bends the wrong way
    return c+30*max(np.degrees(np.arccos(np.clip(d@v,-1,1)))/142-1,0)
EXACT=[(188,193),(202,212),(226,234),(239,246),(257,267)]      # legs clearly visible: no softening
SOFT=dict(R=[],L=[233])      # body turns through side-on here: the knee is neither near nor far
STRAIGHT=dict(R=[(224,226),(242,244),(263,264)],L=[])      # the clip shows a fully stretched leg
# 229-236: depth of the right foot from its floor line: farther up the picture = farther away
HINT=dict(R={224:(-.2,-.2),207:(-.7,-.7),208:(-.65,-.65),209:(-.6,-.6),210:(-.55,-.55),229:(.5,.5),230:(.6,.6),231:(.65,.7),232:(.6,.75),233:(.3,.7),234:(-.3,.75),235:(-.4,.7),236:(-.45,.65),237:(-.7,.5),238:(-.75,.6),239:(-.75,.65),240:(-.7,.6)},L={203:(.5,-.5),204:(.7,-.4),205:(.7,-.3),232:(.4,-.5),233:(0,0),234:(-.6,.5),235:(-.6,.5),236:(-.6,.5)})   # depth of thigh, shin: knee lifted to the camera, heel tucked behind
for s in 'RL':
    sg=np.array([1 if s=='R' else -1,1,1]); ids=[fr.index(f) for f in range(A,B+1)]; O,U,D,L0=[],[],[],[]; l1=np.median(np.linalg.norm(X[:,I['K'+s]]-X[:,I['Q'+s]],axis=1)); l2=np.median(np.linalg.norm(X[:,I['A'+s]]-X[:,I['K'+s]],axis=1))
    for i in ids:
        S,E,F=(X[i,I[k+s]] for k in 'QKA'); Q=frame(i); h=M.get(fr[i],{}).get('h',{}); c_,u_,d_=[],[],[]; L0.append(limits((Q@nz(E-S))*sg,(Q@nz(F-E))*sg))
        for e in roots(S,E,l1):
            for g in roots(e,F,l2):
                d,v=(Q@nz(e-S))*sg,(Q@nz(g-e))*sg; c=limits(d,v)
                for k,q,l in(('k'+s,e-S,l1),('a'+s,g-e,l2)):
                    if k in h: c+=2*(q[1]/l-h[k])**2
                if fr[i] in HINT[s]: c+=8*((e-S)[1]/l1-HINT[s][fr[i]][0])**2+8*((g-e)[1]/l2-HINT[s][fr[i]][1])**2
                c_.append(c); u_.append(np.r_[d,v]); d_.append((e,g))
        O.append(c_); U.append(u_); D.append(d_)
    O,U=np.array(O),np.array(U); n=len(ids); i=ids[0]; Q=frame(i); st=np.r_[(Q@nz(X[i,I['K'+s]]-X[i,I['Q'+s]]))*sg,(Q@nz(X[i,I['A'+s]]-X[i,I['K'+s]]))*sg]; V=O[0]+4*((U[0]-st)**2).sum(1); T=np.zeros((n,4),int)
    for t in range(1,n): c=V[:,None]+2.2*((U[t-1][:,None]-U[t][None])**2).sum(-1); T[t]=c.argmin(0); V=c.min(0)+O[t]
    k=int(V.argmin()); path=[k]
    for t in range(n-1,0,-1): k=T[t][k]; path.append(k)
    path=path[::-1]; W=np.stack([U[t][path[t]] for t in range(n)]).reshape(n,2,3); jump=[(A+t,round(float(((W[t]-W[t-1])**2).sum()),1)) for t in range(1,n) if ((W[t]-W[t-1])**2).sum()>.9]
    for a,b in STRAIGHT[s]:
        for f in range(a,b+1):
            t=f-A; i=ids[t]; S=X[i,I['Q'+s]]; Q=frame(i); g0=D[t][path[t]][1]; best=min((nz(g-S) for g in roots(S,g0,(l1+l2)*.985)),key=lambda d:limits((Q@d)*sg,(Q@d)*sg)+1.5*np.sum(((Q@d)*sg-(W[t,0]+W[t,1])/2)**2)+(40*(d[1]-HINT[s][f][0])**2 if f in HINT[s] else 0)); W[t]=(Q@best)*sg
    keep=np.zeros((n,1,1)); 
    for a,b in STRAIGHT[s]: keep[a-A:b-A+1]=1
    ex_=np.zeros((n,1,1)); 
    for a,b in EXACT: ex_[max(a-A,0):b-A+1]=1
    for f in SOFT[s]: ex_[f-A]=0
    for _ in range(3):
        q=np.linalg.norm(np.diff(W,axis=0),axis=-1); near=np.zeros((n,2)); near[1:]=q; near[:-1]=np.maximum(near[:-1],q); g=np.clip((near-.5)/.5,0,1)[...,None]*.6*(1-keep)*(1-ex_); g[0]=g[-1]=0; av=W.copy(); av[1:-1]=(W[:-2]+W[2:])/2; W=W*(1-g)+av*g; W/=np.linalg.norm(W,axis=-1,keepdims=True)
    for t,i in enumerate(ids):
        Q=frame(i); a0=X[i,I['A'+s]].copy(); e=X[i,I['Q'+s]]+Q.T@(W[t,0]*sg)*l1; g_=e+Q.T@(W[t,1]*sg)*l2; X[i,I['K'+s]]=e; X[i,I['A'+s]]=g_; X[i,I['T'+s]]+=g_-a0
    print(s,'limit cost before %.1f after %.1f'%(sum(L0),sum(O[t][path[t]] for t in range(n))),'jumps',jump); print('  strained before',[(A+t,round(c,1)) for t,c in enumerate(L0) if c>1]); print('  strained after',[(A+t,round(O[t][path[t]],1)) for t in range(n) if O[t][path[t]]>1]); print('  ',''.join('NnfF'[p] for p in path))
# feet: the leg moved in depth, so the foot is aimed again. Toe mark gives the ray, near/far is chosen with ankle limits + continuity
from marks import J as MJ
FTOE={**{('R',f):-1 for f in (203,204,205,206,242,243,244,245,265,266,267)},**{('L',f):1 for f in (262,263,264,265,266,270)}}   # known depth side of the toes (-1 = towards the camera)
def ray(i,u,v): return C+np.array([(u-384)/z['f'][i],1,-((v-z['g'][i])/z['f'][i]+.55/3.5)])
for s in 'RL':
    sg=np.array([1 if s=='R' else -1,1,1]); ids=[fr.index(f) for f in range(A,B+1)]; lf=np.median(np.linalg.norm(X[:,I['T'+s]]-X[:,I['A'+s]],axis=1)); O,U=[],[]
    for i in ids:
        Q=frame(i); K_,A_=X[i,I['K'+s]],X[i,I['A'+s]]; v=(Q@nz(A_-K_))*sg; dn=np.array([0,0,-1.]); ax=np.cross(dn,v); sn,cs=np.linalg.norm(ax),dn@v; ref=np.array([0,1.,0])
        if sn>1e-3: ax/=sn; ref=ref*cs+np.cross(ax,ref)*sn+ax*(ax@ref)*(1-cs)      # front of the shin
        m=M.get(fr[i]); t=X[i,I['T'+s]]
        if m is not None:
            a,q=m['p'][MJ.index('A'+s)],m['p'][MJ.index('T'+s)]
            if np.isfinite(q).all(): t=ray(i,*q)
            if np.isfinite(q).all() and np.isfinite(a).all(): r_=ray(i,*a); t=C+(t-C)+(A_-C)/(A_-C)[1]-(r_-C)      # as an offset from the ankle mark
        c_,u_=[],[]
        for g in roots(A_,t,lf):
            d=(Q@nz(g-A_))*sg; ph=np.degrees(np.arccos(np.clip(d@v,-1,1))); c_.append(6*(max((28 if z['c'+s][i]>.5 else 12)-ph,0)/30)**2+(20 if FTOE.get((s,fr[i]),0)*(g-A_)[1]<0 else 0)+6*(max(ph-108,0)/30)**2+8*max(-(d@ref)+.1,0)**2); u_.append(d)
        O.append(c_); U.append(u_)
    O,U=np.array(O),np.array(U); n=len(ids); V=O[0].copy(); T=np.zeros((n,2),int)
    for k in range(1,n): c=V[:,None]+.8*((U[k-1][:,None]-U[k][None])**2).sum(-1); T[k]=c.argmin(0); V=c.min(0)+O[k]
    k=int(V.argmin()); path=[k]
    for t_ in range(n-1,0,-1): k=T[t_][k]; path.append(k)
    path=path[::-1]; print(s,'foot strained',[(A+k,round(float(O[k][path[k]]),1)) for k in range(n) if O[k][path[k]]>.5])
    for k,i in enumerate(ids):
        if z['c'+s][i]<.5: X[i,I['T'+s]]=X[i,I['A'+s]]+frame(i).T@(U[k][path[k]]*sg)*lf
z['X']=X.astype(z['X'].dtype); np.savez('anim/work/fit.npz',**z)

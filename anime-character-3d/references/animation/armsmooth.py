"""Arms as one smooth motion for the whole clip. The picture fixes where elbow and hand are on screen; this finds the arm directions (in the frame of
the chest) that stay on those places, change speed only as fast as they must, keep the elbow inside its range and the hand outside trunk and head.
Where the clip hides a joint, the motion runs through instead of guessing. solve() is called by rig.py once the chest is known."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
SLACK=dict(R={(211,215):.045,(140,144):.06},L={})      # the drawing shortens the arm more than a real arm can: more room on screen here
# Where the force is loaded: (first, last, wrist, elbow) in m in front of (+) or behind (-) the shoulder, chest frame. The camera looks along the punches, so the marks cannot tell this;
# in the clip the resting fist lies at the ribs with the elbow behind the back, before every strike and while the other fist lands.
LOAD=dict(R=[(202,203,.20,.02),(206,211,.03,-.18),(151,153,.09,-.15),(159,168,.10,-.14),(290,292,.09,-.15)],
          L=[(142,147,.07,-.14),(155,157,.05,-.16),(171,180,.06,-.15),(263,268,.20,.12),(294,298,.05,-.16)])
# the same as a path: frame -> (wrist, elbow). Ending: fist in sight beside the belt, then up in front of the ribs to the guard, never behind the hip
# First punch: from the guard the fist is drawn back beside the ear with the elbow well behind the back (134-144), then it goes.
PATH=dict(R=[{0:(-.06,-.10),68:(-.05,-.10)},{136:(.25,.06),138:(.19,.01),140:(.08,-.09),142:(-.05,-.19),143:(-.09,-.22),144:(-.09,-.22)},{300:(.14,-.05),302:(.16,-.08),309:(.17,-.07),311:(.20,-.04),313:(.24,.0),316:(.26,.05)}],L=[{0:(-.06,-.10),68:(-.05,-.10)}])      # standing still: arms hang beside the hips, not behind them
FLOOR=dict(L=(220,229,.032),R=None)      # hand carries weight on the ground: first, last frame, height of the hand's centre
GUARD=dict(L=[(264,268,.0)],R=[])        # fist kept in front of its own shoulder, not swung out to the side (first, last, sideways m): the clip shows it by the chin
# spinning kick: the arm on the side of the kicking leg swings back against the leg, elbow behind the back at shoulder height, the other one guards the chin
# elbow bend the clip shows although the arm points at the camera (first, last, deg): the counter-swinging right arm of the spinning kick is bent, not stretched out in front
BENT=dict(R=[(206,212,105)],L=[])
def soft(r): a=np.sqrt(1+r*r); return np.sign(r)*np.sqrt(2*(a-1))          # squared for small, straight for large
def solve(s,fr,f,g,Rc,Sp,E0,F0,r,M,J,head,palm,log=True):
    """s side; Rc chest rotation; Sp shoulder; E0,F0 first guess (world); M marks; head: head joint; palm: list of (first,last,finger direction). -> E,F (world, F on the line of the forearm)"""
    n=len(fr); A,B=r['S'+s],r['E'+s]; W=r['W'+s]; L1=np.linalg.norm(B-A); L2=np.linalg.norm(W-B); L3=np.linalg.norm(r['F'+s]-W); T=np.full((n,2,2),np.nan); sg=np.full((n,2),.03)
    def px(P): d=3.5+P[...,1]; return np.stack([384+f*P[...,0]/d,g-f*.55/3.5-f*(P[...,2]-.55)/d],-1)
    ed,fd=nz(E0-Sp),nz(F0-E0); T[:,0]=px(Sp+ed*L1); T[:,1]=px(Sp+ed*L1+fd*(L2+L3))
    for i,k in enumerate(fr):
        if k in M:
            p=np.array(M[k]['p'],float)
            for q,j in enumerate(('E'+s,'F'+s)):
                v=p[J.index(j)]
                if np.isnan(v).any(): sg[i,q]=.2
                else: T[i,q]=v; sg[i,q]=.012 if s=='R' and 206<=k<=212 else .022
    for (a,b),v in SLACK[s].items(): sg[(fr>=a)&(fr<=b)]=v
    fu=np.zeros((n,3)); pw=np.zeros(n)
    for a,b,u,_ in palm: w=np.interp(fr,[a-1.5,a+.5,b-.5,b+1.5],[0,1,1,0]); pw=np.maximum(pw,w); fu[w>0]=nz(np.array(u,float))
    lw=np.zeros(n); lt=np.zeros((n,2))
    for a,b,wr,el in LOAD[s]: w=np.interp(fr,[a-1,a,b,b+1],[0,1,1,0]); q=w>0; lw[q]=w[q]; lt[q]=wr,el
    for p_ in PATH[s]: k_=sorted(p_); q=(fr>=k_[0])&(fr<=k_[-1]); lw[q]=np.clip((fr[q]-k_[0]+1)/4.,0,1); lt[q]=np.stack([np.interp(fr[q],k_,[p_[k][c] for k in k_]) for c in(0,1)],1)
    gw,gt=np.zeros(n),np.zeros(n)
    for a,b,x_ in GUARD[s]: w=np.interp(fr,[a-1,a,b,b+1],[0,1,1,0]); gt[w>0]=x_; gw=np.maximum(gw,w)
    bw,bt=np.zeros(n),np.zeros(n)
    for a,b,d_ in BENT[s]: w=np.interp(fr,[a-1.5,a,b,b+1.5],[0,1,1,0]); bt[w>0]=np.cos(np.radians(d_)); bw=np.maximum(bw,w)
    import os; gz=np.load('anim/work/ground.npy') if os.path.exists('anim/work/ground.npy') else np.zeros(n); fl=FLOOR[s]; flw=np.zeros(n) if fl is None else np.interp(fr,[fl[0]-1,fl[0],fl[1],fl[1]+1],[0,1,1,0])
    m=3.5/f; side=1 if s=='L' else -1; hc=np.einsum('nji,nj->ni',Rc,head-Sp); Sc=np.einsum('nij,nj->ni',np.swapaxes(Rc,1,2),Sp)
    N=np.einsum('nij,j->ni',Rc,np.array([0,0,1.])); rS=np.array(r['S'+s])-np.array([0,.005,0])
    def pos(x):
        x=x.reshape(n,2,3); u,v=nz(x[:,0]),nz(x[:,1]); uw,vw=np.einsum('nij,nj->ni',Rc,u),np.einsum('nij,nj->ni',Rc,v); E=Sp+uw*L1; Wp=E+vw*L2; H=Wp+nz(vw*(1-pw)[:,None]+fu*pw[:,None])*L3; return x,u,v,E,Wp,H,vw
    def res(x,sa,parts=False):
        x,u,v,E,Wp,H,vw=pos(x); o=[]
        for q,P in enumerate((E,H)): o.append((px(P)-T[:,q])*(m/sg[:,q])[:,None])
        for d,k in((u,1.),(v,.85)):
            a=np.zeros((n,3)); a[1:-1]=(d[2:]-2*d[1:-1]+d[:-2])*k/sa; l=np.linalg.norm(a,axis=1,keepdims=True); o.append(a*np.sqrt(2/(1+np.sqrt(1+l*l)))); b=np.zeros((n,3)); b[1:]=(d[1:]-d[:-1])/1.6; o.append(b)
        c=(u*v).sum(-1); o.append(np.maximum(-.74-c,0)[:,None]/.03)                                   # elbow bends 138 deg at most
        o.append(np.maximum(-u[:,1:2]*-1-.80,0)/.08)                                                   # upper arm straight back: no
        dn=np.array([0,0,-1.]); ax=np.cross(np.broadcast_to(dn,u.shape),u); cs=u@dn; ref=np.array([0,-1.,0]); w_=np.maximum(1+cs,.15)[:,None]; rf=ref*cs[:,None]+np.cross(ax,ref)+ax*(ax@ref)[:,None]/w_; pe=v-(v*u).sum(-1,keepdims=True)*u; k=np.linalg.norm(pe,axis=-1)      # turn of the upper arm about its length: 0 = the forearm bends forward
        th=np.degrees(np.arctan2((np.cross(rf,pe)*u).sum(-1),(rf*pe).sum(-1)+1e-9)); o.append((np.clip((k-.15)/.35,0,1)*np.clip(1+cs,0,1)*np.maximum(np.abs(th)-80,0)/22)[:,None])
        for w,rx,ry in((1.,.228,.193),(.6,.218,.183)):                                                   # hand and forearm outside the trunk (chest frame, ellipse)
            c_=rS+u*L1+v*(L2*w+(L3 if w==1 else 0)); e=np.hypot(c_[:,0]/rx,c_[:,1]/ry); k=(c_[:,2]>1.0)&(c_[:,2]<1.52); o.append((np.maximum(1-e,0)*k)[:,None]/.12)
        o.append(((-(u*L1+v*L2)[:,1]-lt[:,0])/.035*lw)[:,None]); o.append(((-(u*L1)[:,1]-lt[:,1])/.025*lw)[:,None])      # loaded arm
        o.append((((u*L1+v*L2)[:,0]-gt)/.04*gw)[:,None])
        o.append((((u*v).sum(-1)-bt)/.10*bw)[:,None])
        if fl is not None: o.append(((H[:,2]+gz-fl[2])/.006*flw)[:,None]); o.append(((Wp[:,2]+gz-fl[2]-.012)/.01*flw)[:,None])
        hd=np.linalg.norm(rS+u*L1+v*(L2+L3)-(rS+hc+np.array([0,-.01,.06])),axis=1); o.append(np.maximum(.165-hd,0)[:,None]/.02)
        o.append((np.linalg.norm(x,axis=-1)-1)/.1); R_=np.concatenate(o,1); return R_ if parts else R_.ravel()
    nr=res(np.ones(n*6),1.,True).shape[1]; Sg=lil_matrix((n*nr,n*6),dtype=int)
    for i in range(n): Sg[i*nr:(i+1)*nr,max(i-1,0)*6:min(i+2,n)*6]=1
    loc=lambda d:np.einsum('nji,nj->ni',Rc,d); x0=np.stack([loc(ed),loc(fd)],1); best=None
    for tag,sig in(('as found',0),('smoothed',1.2),('smoothed more',2.5)):
        x=x0.copy()
        if sig:
            k=np.exp(-.5*(np.arange(-8,9)/sig)**2); k/=k.sum(); x=nz(np.stack([np.stack([np.convolve(np.pad(x[:,q,c],8,'edge'),k,'valid') for c in range(3)],-1) for q in range(2)],1)); 
        x=x.ravel()
        for sa in((.10,.17) if sig else (.17,)): so=least_squares(res,x,args=(sa,),jac_sparsity=Sg,x_scale=1.,max_nfev=40 if sa==.17 else 15,ftol=1e-5); x=so.x
        if log: print('  arm',s,tag,'cost %.1f'%so.cost)
        if best is None or so.cost<best[0]: best=(so.cost,x)
    _,u,v,E,Wp,H,vw=pos(best[1]); er=np.linalg.norm(np.stack([px(E),px(H)],1)-T,axis=-1)*m[:,None]*100; er[sg>.1]=0
    if log: print('  arm',s,'off the picture cm: median %.1f 95%% %.1f worst'%(np.median(er),np.percentile(er,95)),[(int(fr[i//2]),'EF'[i%2],round(float(er.ravel()[i]),1)) for i in np.argsort(-er.ravel())[:8]])
    return E,E+vw*(L2+L3)

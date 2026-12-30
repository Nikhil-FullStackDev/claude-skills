"""Limbs that run through each other are held apart. Hips, ankles, shoulders (and planted or fast hands as far as possible) stay where they are:
a knee or elbow only turns about the line between its two ends, a free hand may also give way a few cm. Solved over a run of frames, so nothing jumps. Called in rig.py after the hand is planted.
WIN: first, last frame of each run with a contact (limbhit.py finds them). limbhit.py measures the result."""
import numpy as np, anatomy
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
WIN=[(186,193),(201,207),(224,236),(246,252)]
FIX={'L':(219,230)}          # planted hand does not give way
OPEN={'R':[(184,196),(202,206)]}         # open hand: fingers count too
nz=lambda v:v/max(np.linalg.norm(v),1e-9); T9=np.linspace(0,1,9)
def seg(a,b,c,d): p=a+(b-a)*T9[:,None]; q=c+(d-c)*T9[:,None]; m=np.linalg.norm(p[:,None]-q[None],axis=-1); return -.004*np.log(np.exp(-(m-m.min())/.004).sum())+m.min()+.004*np.log(3)
def apply(G,JR,fr,show=True):
    at=lambda b,p,i:G[b][i,:3,:3]@p+G[b][i,:3,3]; CH={'legR':('thighR','shinR','footR'),'legL':('thighL','shinL','footL'),'armR':('uparmR','forearmR','handR'),'armL':('uparmL','forearmL','handL')}
    fing=[b for b in G if b[0]=='f' and b[1:2].isupper()]
    for a0,b0 in WIN:
        ix=[int(np.where(fr==f)[0][0]) for f in range(a0,b0+1)]; n=len(ix); P={k:np.array([[at(b,np.array(JR[b],float),i) for b in c] for i in ix]) for k,c in CH.items()}
        rot=lambda b,i,v:G[b][i,:3,:3]@v; ftv={s:np.array([rot('foot'+s,i,np.array([0,-.14,-.05])) for i in ix]) for s in 'RL'}
        hv={s:np.array([rot('hand'+s,i,nz(np.array(JR['hand'+s])-np.array(JR['forearm'+s]))) for i in ix]) for s in 'RL'}
        tr=np.array([[at('pelvis',np.array(JR['pelvis'],float),i),at('chest',np.array(JR['chest'],float)*.45+np.array(JR['neck'],float)*.55,i)] for i in ix])
        def pose(k,j,w,d):
            S,E,H=P[k][j]; H2=H+d; l1,l2=np.linalg.norm(E-S),np.linalg.norm(H-E); D=H2-S; L=min(np.linalg.norm(D),(l1+l2)*.9995); e=nz(D); H2=S+e*L; al=(l1*l1-l2*l2+L*L)/(2*L); p=E-S; p=nz(p-(p@e)*e); q=np.cross(e,p); h=np.sqrt(max(l1*l1-al*al,0)); return S,S+e*al+h*(p*np.cos(w)+q*np.sin(w)),H2
        K=list(CH)
        def sticks(x,j):
            o={}
            for m,k in enumerate(K):
                s=k[-1]; S,E,H=pose(k,j,x[m],x[4+3*'RL'.index(s):7+3*'RL'.index(s)] if k[:3]=='arm' else 0)
                if k[:3]=='leg': o['thigh'+s]=(S*.6+E*.4,E,.066); o['shin'+s]=(E,H,.047); o['foot'+s]=(H,H+ftv[s][j],.042)
                else:
                    o['uparm'+s]=(S*.75+E*.25,E,.045); o['forearm'+s]=(E,H,.036); f=fr[ix[j]]; op=any(p_<=f<=q_ for p_,q_ in OPEN.get(s,[])); o['hand'+s]=(H,H+hv[s][j]*(.17 if op else .08),.055 if op else .034)
            o['trunk']=(tr[j,0],tr[j,1],.10); return o
        PAIR=[(a+s,b+t) for a in('forearm','hand','uparm') for b in('thigh','shin','foot') for s in 'RL' for t in 'RL']+[(a+'R',b+'L') for a in('thigh','shin','foot') for b in('thigh','shin','foot') if not a==b=='thigh']+[(a+s,'trunk') for a in('forearm','hand') for s in 'RL']
        def gap(x):
            A0,A1,B0,B1,RA=[],[],[],[],[]
            for j in range(n):
                o=sticks(x[j],j)
                for a,b in PAIR: A,B_=o[a],o[b]; A0.append(A[0]); A1.append(A[1]); B0.append(B_[0]); B1.append(B_[1]); RA.append(A[2]+B_[2]+.004)
            A0,A1,B0,B1=map(np.array,(A0,A1,B0,B1)); p=A0[:,None]+(A1-A0)[:,None]*T9[:,None]; q=B0[:,None]+(B1-B0)[:,None]*T9[:,None]; d=p[:,:,None]-q[:,None]; m=np.sqrt((d*d).sum(-1)).reshape(len(p),-1); mn=m.min(1); return np.maximum(np.array(RA)-(mn-.004*np.log(np.exp(-(m-mn[:,None])/.004).sum(1))+.004*np.log(3)),0)
        w=np.zeros((n,10))
        for m,k in enumerate(K): w[:,m]=.5 if k[:3]=='leg' else .8
        # hip: turning the knee must not take the thigh past what a hip gives (45 deg in, 60 out); measured for a small roll each way, then taken as a straight line
        T0=np.zeros((n,2)); T1=np.zeros((n,2))
        for m,s in((0,'R'),(1,'L')):
            rest=nz(np.array(JR['shin'+s],float)-np.array(JR['thigh'+s],float)); f0=np.array([0,-1.,0]); f0=nz(f0-(f0@rest)*rest)
            for j,i in enumerate(ix):
                Rp=G['pelvis'][i,:3,:3]; S,E,H=P['leg'+s][j]
                def tn(w): S2,E2,_=pose('leg'+s,j,w,0); a=nz(E-S); q=nz(E2-S); c=np.cross(a,q); e=nz(H-S); RR=Ro.from_rotvec(e*w).as_matrix(); T=Rp.T@RR@G['thigh'+s][i,:3,:3]; return float(anatomy.turn((T@rest)[None],(T@f0)[None],rest,s)[0])
                T0[j,m]=tn(0.); T1[j,m]=(((tn(.1)-tn(-.1)+180)%360)-180)/.2
        def hip(x): t=T0+T1*x[:,:2]; lo=np.minimum(T0,-45); return np.concatenate([(np.maximum(lo-t,0)/3).ravel(),(np.maximum(t-np.maximum(T0,60),0)/3).ravel(),(np.maximum(-45-t,0)/25).ravel()])
        ed=np.array([3. if j in(0,n-1) else 1. for j in range(n)])
        for q,s in enumerate('RL'):
            w[:,4+3*q:7+3*q]=.05
            if s in FIX: w[[j for j in range(n) if FIX[s][0]<=fr[ix[j]]<=FIX[s][1]],4+3*q:7+3*q]=.0008
        def res(v): x=v.reshape(n,10); dd=np.diff(np.vstack([np.zeros(10),x,np.zeros(10)]),2,axis=0); return np.concatenate([gap(x)/.006,(x/w*ed[:,None]).ravel()*1.2,(dd/w).ravel()*1.6,hip(x)])
        from scipy.sparse import lil_matrix
        nr=len(PAIR); SP=lil_matrix((n*nr+2*n*10+6*n,n*10),dtype=int)
        for j in range(n):
            SP[j*nr:(j+1)*nr,j*10:j*10+10]=1
            for h_ in range(3):
                for m in(0,1): SP[n*nr+2*n*10+h_*2*n+j*2+m,j*10+m]=1
            for c in range(10):
                SP[n*nr+j*10+c,j*10+c]=1
                for t in(-1,0,1):
                    if 0<=j+t<n: SP[n*nr+n*10+j*10+c,(j+t)*10+c]=1
        g0=gap(np.zeros((n,10))).reshape(n,-1); bad=g0.max(1)>.03; b=np.clip(np.convolve(np.pad(bad.astype(float),2),[.3,.7,1,.7,.3],'valid'),0,1); best=None      # limbs right through each other: no way out from the middle, so try both sides of each knee
        for kr,kl in ([(0,0)] if not bad.any() else [(p_,q_) for p_ in(-.45,0,.45) for q_ in(-.45,0,.45)]):
            v0=np.full((n,10),1e-4); v0[:,0]+=kr*b; v0[:,1]+=kl*b; o_=least_squares(res,v0.ravel(),jac_sparsity=SP,max_nfev=25)
            if best is None or o_.cost<best.cost: best=o_
        x=best.x.reshape(n,10); g1=gap(x).reshape(n,-1)
        for j,i in enumerate(ix):
            for m,k in enumerate(K):
                S,E,H=P[k][j]; d=x[j,4+3*'RL'.index(k[-1]):7+3*'RL'.index(k[-1])] if k[:3]=='arm' else 0; S2,E2,H2=pose(k,j,x[j,m],d); up,lo,end=CH[k]
                fold=np.linalg.norm(np.cross(nz(E-S),nz(H-E)))
                def frame(a,b,c): t=nz(b-a); z=np.cross(t,nz(c-b)); z=nz(z); return np.stack([t,np.cross(z,t),z],1)
                if fold<.05: continue
                A,A2=frame(S,E,H),frame(S2,E2,H2); R=A2@A.T; G[up][i,:3,:3]=R@G[up][i,:3,:3]; G[up][i,:3,3]=S2-G[up][i,:3,:3]@JR[up]
                B1=np.stack([nz(H-E),np.cross(A[:,2],nz(H-E)),A[:,2]],1); B2=np.stack([nz(H2-E2),np.cross(A2[:,2],nz(H2-E2)),A2[:,2]],1); G[lo][i,:3,:3]=B2@B1.T@G[lo][i,:3,:3]; G[lo][i,:3,3]=E2-G[lo][i,:3,:3]@JR[lo]
                for b in[end]+[b for b in fing if b[-1]==k[-1] and k[:3]=='arm']: G[b][i,:3,3]+=H2-H
        if show: print('APART',a0,b0,'deepest cm before>after',' '.join(f'{fr[i]}:{100*max(g0[j].max()-.004,0):.1f}>{100*max(g1[j].max()-.004,0):.1f}' for j,i in enumerate(ix)),'| turn deg R knee L knee R elbow L elbow',np.abs(np.degrees(x[:,:4])).max(0).round().astype(int).tolist(),'hands gave cm',(100*np.linalg.norm(x[:,4:7],axis=1).max()).round(1),(100*np.linalg.norm(x[:,7:10],axis=1).max()).round(1))

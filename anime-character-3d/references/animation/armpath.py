"""Front/back choice of the arms, frames A..B. A picture fixes the ray of elbow and hand but not whether they lie nearer or farther than the
previous joint: 2x2 choices per frame. The best path over time is found with shoulder/elbow limits in the chest frame + continuity (Viterbi).
The screen position of elbow and hand is not changed.   python armpath.py A B"""
import sys,numpy as np; sys.path.insert(0,'anim'); from marks import load,HINT
# frames read directly from the clip: the arm keeps its marked place on screen, no softening
EXACT=[(197,200),(205,213),(230,234),(236,260)]
A,B=int(sys.argv[1]),int(sys.argv[2]); z=dict(np.load('anim/work/fit_before_arms.npz',allow_pickle=False)); X=z['X'].astype(float).copy(); fr=list(z['fr']); N=[str(q) for q in z['N']]; I={n:i for i,n in enumerate(N)}; M=load(); C=np.array([0,-3.5,.55]); nz=lambda v:v/(np.linalg.norm(v)+1e-9)
def roots(p,t,L):
    d=nz(t-C); m=p-C; b=m@d; q=m@m-b*b; h=L*L-q; r=np.sqrt(max(h,0)); o=[]
    for s in(-1,1): o.append(p+nz(C+d*(b+s*r)-p)*L)   # nearer, farther
    return o
def frame(i):
    P,Nk=X[i,I['P']],X[i,I['N']]; w=nz(Nk-P); r=X[i,I['SR']]-X[i,I['SL']]; r=nz(r-(r@w)*w); f=np.cross(w,r); return np.stack([r,f,w])   # his right, forward, up
def limits(d,v,s,hand):
    # d, v: upper arm and forearm in (outward, forward, up); hand relative to the trunk centre line
    o,f,w=d; b=max(-f,0); c=3*max(b-.72,0)**2*10+14*max(-o-.05,0)*b+5*max(w+.1,0)*max(b-.25,0)*2+6*max(-o-.8,0)
    e=v-(v@d)*d; k=np.linalg.norm(e)
    if k>.2:
        dn=np.array([0,0,-1.]); ax=np.cross(dn,d); sn,cs=np.linalg.norm(ax),dn@d; ref=np.array([0,1.,0])
        if sn>1e-3: ax/=sn; ref=ref*cs+np.cross(ax,ref)*sn+ax*(ax@ref)*(1-cs)
        th=np.degrees(np.arctan2(np.cross(ref,e/k)@d,ref@(e/k)))        # turn of the upper arm about its length, 0 = forearm flexes forward
        c+=k*2.5*(max(abs(th)-75,0)/45)**2
    c+=4*max(np.degrees(np.arccos(np.clip(d@v,-1,1)))/150-1,0)*10
    q=1-np.hypot(hand[0]/.17,hand[1]/.13); c+=8*max(q,0)*(0<hand[2]<.5); c+=2.5*max(-hand[1]-.12,0)*(abs(hand[0])<.25)*10*(-.1<hand[2]<.6)
    return c
rep={}
for s in 'RL':
    ids=[fr.index(f) for f in range(A,B+1)]; O=[]; U=[]; D=[]
    for i in ids:
        S,E,F=(X[i,I[k+s]] for k in 'SEF'); L1,L2=.5*(np.linalg.norm(E-S)+np.median(np.linalg.norm(X[:,I['E'+s]]-X[:,I['S'+s]],axis=1))),.5*(np.linalg.norm(F-E)+np.median(np.linalg.norm(X[:,I['F'+s]]-X[:,I['E'+s]],axis=1))); Q=frame(i); sg=np.array([1 if s=='R' else -1,1,1]); h=M.get(fr[i],{}).get('h',{}); c_,u_,d_=[],[],[]
        for a,e in enumerate(roots(S,E,L1)):
            for b,g in enumerate(roots(e,F,L2)):
                d,v=(Q@nz(e-S))*sg,(Q@nz(g-e))*sg; c=limits(d,v,s,(Q@(g-X[i,I['P']]))*sg)
                for k,p,q,l in(('e'+s,S,e,L1),('f'+s,e,g,L2)):
                    if k in h and (s=='R' or True): c+=(10 if k in HINT.get(int(fr[i]),{}) else 1.5)*((q-p)[1]/l-h[k])**2
                c_.append(c); u_.append(np.r_[d,v]); d_.append((e,g))
        O.append(c_); U.append(u_); D.append(d_)
    O=np.array(O); U=np.array(U); n=len(ids); V=O[0].copy(); T=np.zeros((n,4),int)
    for f_,V0 in((A,V),): V0+=4*((U[0]-np.r_[*( (frame(ids[0])@nz(X[ids[0],I['E'+s]]-X[ids[0],I['S'+s]]))*np.array([1 if s=='R' else -1,1,1]),(frame(ids[0])@nz(X[ids[0],I['F'+s]]-X[ids[0],I['E'+s]]))*np.array([1 if s=='R' else -1,1,1]))])**2).sum(1)
    for t in range(1,n):
        c=V[:,None]+1.6*((U[t-1][:,None]-U[t][None])**2).sum(-1); T[t]=c.argmin(0); V=c.min(0)+O[t]
    k=int(V.argmin()); path=[k]
    for t in range(n-1,0,-1): k=T[t][k]; path.append(k)
    path=path[::-1]; jump=[A+t for t in range(1,n) if ((U[t][path[t]]-U[t-1][path[t-1]])**2).sum()>1.2]
    # a change of side inside one frame is spread over its neighbours (directions in the chest frame, so a spin of the body does not count)
    sgn=np.array([1 if s=='R' else -1,1,1]); Fm=[frame(i) for i in ids]; W=np.stack([U[t][path[t]] for t in range(n)]).reshape(n,2,3)
    for _ in range(3):
        st=np.linalg.norm(np.diff(W,axis=0),axis=-1); near=np.zeros((n,2)); near[1:]=np.maximum(near[1:],st); near[:-1]=np.maximum(near[:-1],st); g=np.clip((near-.55)/.5,0,1)[...,None]*.4
        for a_,b_ in EXACT: g[max(a_-A,0):max(b_-A+1,0)]=0
        g[0]=g[-1]=0; av=W.copy(); av[1:-1]=(W[:-2]+W[2:])/2; W=W*(1-g)+av*g; W/=np.linalg.norm(W,axis=-1,keepdims=True)
    for t,i in enumerate(ids):
        e,g_=D[t][path[t]]; S=X[i,I['S'+s]].copy(); l1,l2=np.linalg.norm(e-S),np.linalg.norm(g_-e); D[t][path[t]]=(S+Fm[t].T@(W[t,0]*sgn)*l1,); D[t][path[t]]+=(D[t][path[t]][0]+Fm[t].T@(W[t,1]*sgn)*l2,)
    # softening can cut a corner through the body: push hand and forearm out of the trunk again
    for t,i in enumerate(ids):
        e,g_=(np.array(q) for q in D[t][path[t]]); S=X[i,I['S'+s]]; l1,l2=np.linalg.norm(e-S),np.linalg.norm(g_-e); P0=X[i,I['P']]; hN=np.linalg.norm(X[i,I['N']]-P0); Q=Fm[t]
        for _ in range(12):
            mv=0
            for w_ in(1.15,.8,.5):
                c=Q@(e+(g_-e)*w_-P0)
                if -.1<c[2]<hN: 
                    ed=np.hypot(c[0]/.215,c[1]/.185)
                    if ed<1:
                        n_=np.array([c[0],max(c[1],.02),0]); n_/=np.linalg.norm(n_); d_=Q.T@n_*(1-ed)*.12; g_=g_+d_*w_; e=e+d_*.4; mv=1
            e=S+nz(e-S)*l1; g_=e+nz(g_-e)*l2
            if not mv: break
        D[t][path[t]]=(e,g_)
    old=[]; 
    for t,i in enumerate(ids): e,g=D[t][path[t]]; old.append(limits(*[(frame(i)@nz(X[i,I[b]]-X[i,I[a]]))*np.array([1 if s=='R' else -1,1,1]) for a,b in(('S'+s,'E'+s),('E'+s,'F'+s))],s,(frame(i)@(X[i,I['F'+s]]-X[i,I['P']]))*np.array([1 if s=='R' else -1,1,1]))); X[i,I['E'+s]],X[i,I['F'+s]]=e,g
    print(s,'limit cost before %.1f after %.1f'%(sum(old),sum(O[t][path[t]] for t in range(n))),'jumps',jump); print('  still strained',[(A+t,round(O[t][path[t]],1)) for t in range(n) if O[t][path[t]]>1.2])
    print('  signs',''.join('NnfF'[p] for p in path),'(N both near, n upper near, f upper far fore near, F both far)')
# 170-172: left forearm grazes the chest. Move it along the line of sight, so the picture stays the same
for f,q in((168,.015),(169,.045),(170,.08),(171,.1),(172,.08),(173,.045),(174,.015)):
    i=fr.index(f)
    for j,w in(('EL',.4),('FL',1)): P_=X[i,I[j]]; X[i,I[j]]=P_+nz(P_-C)*q*w
z['X']=X.astype(z['X'].dtype); np.savez('anim/work/fit.npz',**z)

"""Length of the stance, front to back. The camera looks along the punches, so the solve could not see it and put both feet almost under the hips. The floor tells it: a foot that stands lower in the
picture stands nearer. Every joint of the leg stays on its own view line, only its depth changes; knees are solved again. Called once in rig.py before the body is built."""
import numpy as np
cam=np.array([0,-3.5,.55]); u_=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
SPAN=[(62,183),(213,219),(274,286),(288,360)]        # frames in which he stands on both feet
def measure(fo,g):
    """left foot behind the right one (m, + = further from the camera), from the floor, at the hand-marked frames"""
    from marks import load,J; M=load(); o={}
    for f in M:
        p=np.array(M[f]['p'],float); hz=g[f]-fo[f]*.55/3.5; d=[fo[f]*.53/max(p[J.index('T'+s)][1]-hz,1)-3.5 for s in 'RL']; o[f]=d[1]-d[0]
    return o
def apply(X,NM,fo,g,show=True):
    m=measure(fo,g); n=len(X); D=np.zeros(n); W=np.zeros(n); ix={k:NM.index(k) for k in('P','QR','KR','AR','TR','QL','KL','AL','TL')}; l1=np.median(np.linalg.norm(X[:,ix['KR']]-X[:,ix['QR']],axis=1)); l2=np.median(np.linalg.norm(X[:,ix['AR']]-X[:,ix['KR']],axis=1)); lf=np.median(np.linalg.norm(X[:,ix['TR']]-X[:,ix['AR']],axis=1))
    for a,b in SPAN:
        k=np.array([f for f in sorted(m) if a<=f<=b and abs(m[f])<1.5 and np.isfinite(m[f])]); v=np.array([m[f] for f in k])
        for f in range(a,b+1):
            w=np.exp(-.5*((k-f)/3.)**2)+1e-9; q=np.sum(w*v)/w.sum(); w=w/(1+((v-q)/.15)**2); D[f]=np.sum(w*v)/w.sum()
        W[a:b+1]=1
        for e in range(1,4):
            if a>62 and a-e>=0: W[a-e]=max(W[a-e],1-e/3.); D[a-e]=D[a] if W[a-e]==1-e/3. else D[a-e]
            if b<360: W[b+e]=max(W[b+e],1-e/3.); D[b+e]=D[b] if W[b+e]==1-e/3. else D[b+e]
    D*=np.interp(np.arange(n),[288,303,320],[1,.8,.65])      # ending: the drawn boots grow towards the lens, taken as depth that stretched the legs
    D[:62]=D[62]; W[:62]=1; lim=(l1+l2)*.985; out=np.zeros(n); C=np.zeros(n)
    mv=lambda p,y:cam+(p-cam)*(3.5+y)/(3.5+p[1])
    def knee(f,s,q,yt):
        """leg with its ankle at depth yt: knee, how far off its view line (m), ankle, toes"""
        Q,K,A,T=[X0[f,ix[j+s]] for j in 'QKAT']; A2=mv(A,yt); T2=mv(T,yt+(T[1]-A[1])); e=A2-Q; L=np.linalg.norm(e)
        if L>lim: return None,None,None,None
        e=e/L; al=(l1*l1-l2*l2+L*L)/(2*L); h=np.sqrt(max(l1*l1-al*al,0)); b=K-Q; b=b-(b@e)*e; b=u_(b+np.array([0,-.03,0])); c_=np.cross(e,b); P=Q+e*al+h*(b*np.cos(TH)+c_*np.sin(TH))
        dk=u_(K-cam); of=np.linalg.norm((P-cam)-((P-cam)@dk)[:,None]*dk,axis=1); fw=T2-A2; fw=u_(u_(fw*[1,1,0])+[0,-.6,0]); kn=(P-Q-e*al)@fw; j=np.argmin((of/.02)**2+(TH[:,0]/1.5)**2+(np.maximum(.4*h-kn,0)/.03)**2); return P[j],of[j],A2,T2
    X0=X.copy(); TH=np.radians(np.arange(-180,180,5))[:,None]
    for f in range(n):
        if W[f]<=0: continue
        y0=X[f,ix['P'],1]; now=X[f,ix['AL'],1]-X[f,ix['AR'],1]
        d=now+(D[f]-now)*W[f]; best=None; m_=(9e9,)              # three wishes: length the floor shows, knees on their marks, weight between the feet
        for t in np.linspace(1,0,11):
            dt=now+(d-now)*t
            for c in np.arange(-.25,.251,.05):
                e=[knee(f,s_,q,y0+c+q*dt/2)[1] for s_,q in(('R',-1),('L',1))]
                if None in e: continue
                v=(max(e)/.05)**2+((dt-d)/.30)**2+(c/.12)**2
                if v<m_[0]: m_=(v,dt,c)
        if m_[0]<9e8: best=m_[1:]
        if best: out[f],C[f]=best
        else: W[f]=0
    k=np.array([.06,.12,.2,.24,.2,.12,.06]); ok=W>0
    sm=lambda v:np.where(ok,np.convolve(np.pad(np.where(ok,v,0),3,'edge'),k,'valid')/np.maximum(np.convolve(np.pad(ok.astype(float),3,'edge'),k,'valid'),1e-6),v); out,C=sm(out),sm(C)
    for f in range(n):
        if not ok[f]: continue
        y0=X[f,ix['P'],1]
        for s,q in(('R',-1),('L',1)):
            A=X0[f,ix['A'+s]]; yt=y0+C[f]+q*out[f]/2; yt=A[1]+(yt-A[1])*min(1,W[f]); o=knee(f,s,q,yt)
            if o[0] is None: continue
            X[f,ix['K'+s]],X[f,ix['A'+s]]=o[0],o[2]; X[f,ix['T'+s]]=o[2]+u_(o[3]-o[2])*lf
    if show: print('STANCE length cm, from the floor -> used:',' '.join(f'{f}:{100*D[f]:.0f}>{100*out[f]:.0f}' for f in(100,120,140,147,151,155,160,170,178,216,276,282,292,296,304,340)))

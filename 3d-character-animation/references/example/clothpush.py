"""Cloth against the body. Tested on a fine set of points between the cloth nodes, so an arm cannot slip through a gap of the coarse grid.
The body is always on the inner side of the cloth: a limb that has come through is pushed back to the inner side, not out at the far one."""
import numpy as np
nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
class Push:
    def __init__(s,nr,nc,sign,first=.7,sub=3,deep=.13,cap=.03):
        """sign: +1 when cross(across, down) points away from the body. first: rows above this stay as they are (seam at the shoulders or waist)"""
        B=[]
        for a in np.arange(0,(nr-1)*sub+1)/sub:
            for b in np.arange(0,(nc-1)*sub+1)/sub:
                if a<first: continue
                i,j=min(int(a),nr-2),min(int(b),nc-2); u,v=a-i,b-j; w=np.zeros(nr*nc); w[i*nc+j]=(1-u)*(1-v); w[i*nc+j+1]=(1-u)*v; w[(i+1)*nc+j]=u*(1-v); w[(i+1)*nc+j+1]=u*v; B.append(w)
        s.B=np.array(B); s.nr,s.nc,s.sign,s.deep,s.cap=nr,nc,sign,deep,cap; s.top=np.zeros(nr*nc,bool); s.top[:nc]=True
    def normals(s,p):      # smoothed over the neighbours, so a fold does not turn a push round
        g=p.reshape(s.nr,s.nc,3); N=nz(np.cross(np.gradient(g,axis=1),np.gradient(g,axis=0)))
        for _ in range(2): q=np.pad(N,((1,1),(1,1),(0,0)),'edge'); N=nz(q[1:-1,1:-1]*.4+(q[:-2,1:-1]+q[2:,1:-1]+q[1:-1,:-2]+q[1:-1,2:])*.15)
        return N.reshape(-1,3)*s.sign
    def __call__(s,p,a,b,rad,rounds=1,gain=1.):
        """p nodes, a,b,rad capsules (k,3),(k,3),(k,)"""
        p=p.copy()
        for _ in range(rounds):
            S=s.B@p; N=nz(s.B@s.normals(p)); ab=b-a; d0=S[:,None]-a[None]; u=np.clip((d0*ab).sum(-1)/np.maximum((ab*ab).sum(-1),1e-9),0,1); D=d0-u[...,None]*ab     # samples x capsules
            h=(D*N[:,None]).sum(-1); t2=((D-h[...,None]*N[:,None])**2).sum(-1); need=np.sqrt(np.maximum(rad**2-t2,0))-h; need=np.where((t2<(rad*.95)**2)&(h>-s.deep)&(need>0),need,0); k=need.argmax(1); m=np.minimum(need[np.arange(len(S)),k],s.cap); hit=m>0
            if not hit.any(): break
            w=s.B[hit]; q=w.T@(N[hit]*m[hit][:,None]); c=w.sum(0); mx=w.max(0); dp=q/np.maximum(c,1e-9)[:,None]*np.minimum(mx*1.6,1)[:,None]; dp[s.top]=0; p=p+dp*gain
        return p

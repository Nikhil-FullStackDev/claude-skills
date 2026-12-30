"""Quiet parts: feet stay where they stand. The solve is relative to the camera, so a slow zoom came out as sliding feet, and small reading errors as trembling legs.
In a span one foot (ANCHOR) never leaves its spot: the whole body is moved with it in depth and the zoom takes up the difference, so the picture stays the same. The other foot has fixed places and
steps between them. Hips and knees run on smooth paths."""
import numpy as np
u_=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def gs(v,sig,a,b):
    n=int(4*sig)+1; k=np.exp(-.5*(np.arange(-n,n+1)/sig)**2); k/=k.sum(); p=v[a:b+1]; q=np.concatenate([2*p[:1]-p[n:0:-1] if len(p)>n else np.repeat(p[:1],n,0),p,2*p[-1:]-p[-2:-n-2:-1] if len(p)>n else np.repeat(p[-1:],n,0)]); q=q.reshape(len(q),-1)
    return np.stack([np.convolve(q[:,c],k,'valid') for c in range(q.shape[1])],1).reshape(p.shape)
# first, last frame, standing foot, places of the other foot (first, last), which end keeps its depth, smoothing in frames
SPAN=[(62,143,'L',[(62,85),(103,143)],'last',3.),(303,360,'L',[(303,312),(334,360)],'first',3.)]
def apply(X,NM,ft):
    ix=lambda j:NM.index(j); f,g=ft['f'].astype(float).copy(),ft['g'].astype(float).copy()
    for a,b,s,pl,end,sg in SPAN:
        o='R' if s=='L' else 'L'; l1=np.median(np.linalg.norm(X[:,ix('K'+s)]-X[:,ix('Q'+s)],axis=1)); l2=np.median(np.linalg.norm(X[:,ix('A'+s)]-X[:,ix('K'+s)],axis=1)); hz=g-f*.55/3.5
        for j in range(X.shape[1]):
            if NM[j][0] in 'PQNKAT': X[a:b+1,j]=gs(X[:,j],sg,a,b)*1.
        i=np.arange(a,b+1); A=X[i,ix('A'+s)].copy(); ref=np.median(A[-12:],0) if end=='last' else np.median(A[:6],0); dy=ref[1]-A[:,1]; P=X[i,ix('P'),1].copy(); k=(3.5+P+dy)/(3.5+P); X[a:b+1,:,1]+=dy[:,None]; f[i]*=k; g[i]=hz[i]+f[i]*.55/3.5
        D=X[i,ix('A'+s)]; t=X[i,ix('T'+s)]-D; at=np.median(D,0); X[i,ix('A'+s)]=at; X[i,ix('T'+s)]=at+t
        D=X[i,ix('A'+o)].copy(); t=X[i,ix('T'+o)]-D; q=[np.median(D[(i>=x)&(i<=y)],0) for x,y in pl]; n=D.copy()
        for m,(x,y) in enumerate(pl):
            n[(i>=x)&(i<=y)]=q[m]
            if m+1<len(pl): e=(i>y)&(i<pl[m+1][0]); w=(i[e]-y)/(pl[m+1][0]-y); w=w*w*(3-2*w); n[e]=q[m]+(q[m+1]-q[m])*w[:,None]; h=(D[e,2]-min(q[m][2],q[m+1][2])).clip(0); n[e,2]=q[m][2]+(q[m+1][2]-q[m][2])*w+h
        X[i,ix('A'+o)]=n; X[i,ix('T'+o)]=n+t
        for c in 'RL':
            Q,K,E=[X[i,ix(j+c)] for j in 'QKA']; e=E-Q; L=np.linalg.norm(e,axis=1); u=e/L[:,None]; L2=np.minimum(L,(l1+l2)*.998); al=(l1*l1-l2*l2+L2*L2)/(2*L2); h=np.sqrt(np.maximum(l1*l1-al*al,0)); d=K-Q; d=u_(d-(d*u).sum(1,keepdims=True)*u); d=gs(d,sg,0,len(d)-1); d=u_(d-(d*u).sum(1,keepdims=True)*u); X[i,ix('K'+c)]=Q+u*al[:,None]+d*h[:,None]
        print('CALM',a,b,'depth moved with the foot, cm %.0f..%.0f'%(100*dy.min(),100*dy.max()),'other foot at',[(100*v).round().tolist() for v in q])
    ft['f'],ft['g']=f,g

"""Standing collar and neck band measured on a frontal frame of the clip (64), as open surfaces around the neck. Both stay on the chest; only the neck band goes with the neck (weights in rig.py).
Coordinates: rest pose of the model in metres, x to image right, -y to the front. Used by rig.py; build_anim.py makes the meshes."""
import numpy as np; from scipy.spatial.transform import Rotation as Ro
ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
# half of the collar from the front edge (0) round to the middle of the back (1): foot on the shoulders and upper rim. x, y, z
FOOT=np.array([(0,.054,-.090,1.484),(.18,.080,-.066,1.507),(.42,.100,-.010,1.548),(.70,.078,.062,1.556),(1,0,.092,1.552)])
RIM =np.array([(0,.152,-.078,1.602),(.10,.154,-.046,1.612),(.35,.146,.026,1.636),(.68,.094,.106,1.654),(1,0,.132,1.660)])
NU,NV=120,22; TH=.0030; KS=11
def curve(T,u):
    from scipy.interpolate import PchipInterpolator; return PchipInterpolator(T[:,0],T[:,1:])(u)
def sheet(P,nu,nv,closed=False):
    """double sheet (inside first), returns points, quads, (side, row, column) of every quad"""
    X=P.reshape(nu,nv,3); du=np.gradient(X,axis=0); dv=np.gradient(X,axis=1); N=np.cross(du,dv); N/=np.maximum(np.linalg.norm(N,axis=-1,keepdims=True),1e-9); N*=np.sign((N*X*[1,1,0]).sum(-1).mean()); V=np.concatenate([(X-N*TH/2).reshape(-1,3),(X+N*TH/2).reshape(-1,3)]); F=[];I=[]; o=nu*nv
    for s in(0,1):
        for i in range(nu-1):
            for j in range(nv-1): a=s*o+i*nv+j; q=[a,a+1,a+nv+1,a+nv]; F.append(q if s==0 else q[::-1]); I.append((s,j,i))
    rim=[(i,nv-1,i+1,nv-1) for i in range(nu-1)]+[(0,j+1,0,j) for j in range(nv-1)][::-1]
    rim=[(0,j,0,j+1) for j in range(nv-1)]+[(i,nv-1,i+1,nv-1) for i in range(nu-1)]+[(nu-1,j+1,nu-1,j) for j in range(nv-2,-1,-1)]
    for i,j,k,l in rim: a,b=i*nv+j,k*nv+l; F.append([a,o+a,o+b,b]); I.append((2,j,i))
    return V,np.array(F),np.array(I)
def outward(V,F,c):      # does the first side look towards the axis?
    a=V[F[:,0]]; n=np.cross(V[F[:,1]]-a,V[F[:,2]]-a); m=V[F].mean(1); r=(m-c)*[1,1,0]; return (n*r).sum(1)
def collar():
    u=np.linspace(-1,1,NU); t=1-np.abs(u); sg=np.where(u<0,-1,1)[:,None]*np.array([1,0,0])+np.array([0,1,1]); a,b=curve(FOOT,t)*sg,curve(RIM,t)*sg; bd=(.22+.55*ss((t-.10)/.55))[:,None]; j=np.arange(NV)[None,:]; v=np.where(j<=KS,bd*j/KS,bd+(1-bd)*(j-KS)/(NV-1-KS))[:,:,None]      # row KS runs along the edge of the lining's shadow, so that edge is smooth
    h=v**(1.05+1.05*np.exp(-(t/.10)**2))[:,None,None]      # the front edge bends outwards late, the sides lean out at once: the lining shows from the front
    P=a[:,None]+(b-a)[:,None]*np.concatenate([h,h,np.broadcast_to(v,h.shape)],-1); V,F,I=sheet(P.reshape(-1,3),NU,NV); w=np.tile(v.reshape(-1),2)
    if outward(V,F[:(NU-1)*(NV-1)],np.array([0,.0,0])).mean()>0: F=F[:,::-1]
    s,j,i=I.T; m=np.where(s==0,np.where(j<KS,1,0),2); m[s==2]=3; m[(s==1)&(j>=NV-3)]=3; return V,F,m,ss(w*1.05)
GU,GV=72,12
def guard():
    z=np.linspace(0,1,GV)[None,:]; th0=np.linspace(-1,1,GU)[:,None]; nt=ss((z-.5)/.5); gap=.010+.085*nt; th=th0*(np.pi-gap)                                     # 0 = back, +-pi = front, open in front towards the top
    fr=(1-np.cos(th))/2; top=1.584-.036*fr**1.2; bot=1.500-.052*fr; Z=bot+(top-bot)*z; k=(1-z)**1.6; rx=.0555+.034*k; ry=.0605+.024*k; P=np.stack([rx*np.sin(th),.000+ry*np.cos(th)*np.where(np.cos(th)>0,.95,1.),Z],-1)
    V,F,I=sheet(P.reshape(-1,3),GU,GV); w=np.tile(np.tile(np.linspace(0,1,GV),GU),2)
    if outward(V,F[:(GU-1)*(GV-1)],np.zeros(3)).mean()>0: F=F[:,::-1]
    s,j,i=I.T; m=np.where(s==0,1,0); m[(s==1)&((i<2)|(i>GU-4))]=2; m[(s==1)&(j==GV-2)]=1; m[s==2]=1; return V,F,m,ss((w-.1)/.8)

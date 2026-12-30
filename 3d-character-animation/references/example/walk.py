"""His path over the floor. The solve is relative to the camera, but in the clip the camera travels, so a foot that carries him seemed to slide. Here the foot in STAND stays on its spot; what is left is
the camera's own travel: body and clip camera get the same shift, so the picture through that camera does not change at all. In the air the camera coasts to rest."""
import numpy as np
# first, last, foot, point of the foot that stays (0 = ankle, 1 = toes)
STAND=[(62,183,'L',.6),(183,198,'R',.5),(198,214,'L',.15),(214,233,'L',.85),(233,237,'R',.6),(250,256,'L',.6),(271,273,'R',.6),(273,360,'L',.5)]
SMOOTH=.6
def path(G,JR,r,fr):
    n=len(fr); v=np.full((n,2),np.nan); v[:63]=0
    for a,b,s,t in STAND:
        p=np.array(JR['foot'+s])*(1-t)+np.array(r['T'+s])*t; P=np.einsum('nij,j->ni',G['foot'+s][:,:3,:3],p)+G['foot'+s][:,:3,3]; v[a+1:b+1]=-(P[a+1:b+1,:2]-P[a:b,:2])
    i=np.arange(n); air=np.isnan(v[:,0]); v[air]=0
    for f in i[air]:
        q=i[~air]; k=q[q<f].max(); v[f]=v[k]*np.exp(-(f-k)/2.)
    # the foot on the ground holds the path, but the hips must not jerk for it: least squares between foot slip and the hips' change of speed. Where he stands quietly nothing changes
    p=np.einsum('nij,j->ni',G['pelvis'][:,:3,:3],np.array(JR['pelvis']))+G['pelvis'][:,:3,3]; p=p[:,:2]; from scipy.sparse import diags,identity; from scipy.sparse.linalg import spsolve
    D1=diags([-1,1],[0,1],shape=(n-1,n)); D2=diags([1,-2,1],[0,1,2],shape=(n-2,n)); W=np.where(air[1:],.15,1.); a_=np.linalg.norm(D2@(np.cumsum(v,0)+p),axis=1); rb=1/np.sqrt(1+(.02/np.maximum(a_,1e-6))**2)*SMOOTH      # only where the hips really jerk
    M=(D1.T@diags(W)@D1+D2.T@diags(rb)@D2+identity(n)*1e-9).tocsc(); w=spsolve(M,D1.T@(W[:,None]*v[1:])-D2.T@(rb[:,None]*(D2@p))); w-=w[62]; w[:63]=0; sl=np.linalg.norm(np.diff(w,axis=0)-v[1:],axis=1)*100*(~air[1:]); o=np.argsort(-sl)[:8]
    print('WALK foot slip given away for smooth hips, cm a frame: worst',sorted((int(i+1),round(float(sl[i]),1)) for i in o),'| hips jerk cm/frame2 95%% %.1f -> %.1f'%tuple(np.percentile(np.linalg.norm(D2@(q+p),axis=1),95)*100 for q in(np.cumsum(v,0),w)))
    print('WALK camera travel cm: x %.0f..%.0f  y %.0f..%.0f, fastest %.0f a frame at %d'%(*[100*x for x in(w[:,0].min(),w[:,0].max(),w[:,1].min(),w[:,1].max())],100*np.linalg.norm(v,axis=1).max(),int(np.linalg.norm(v,axis=1).argmax()))); return w

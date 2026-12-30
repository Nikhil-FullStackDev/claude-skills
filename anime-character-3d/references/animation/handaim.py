"""Which way every palm looks, keyed over the whole clip and read from the enlarged hands (cliphand.py): (frame, palm direction, finger direction). Directions in the picture: x right, y away from the camera, z up.
None = the forearm as solved / fingers in line with the forearm. The turn about the forearm (pronation) is shared by forearm and wrist, the rest is a bend of the wrist inside its range; between keys both travel smoothly."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation as Ro
import handpose as H
nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
KEY=dict(
 R=[(80,None,None),(98,(.5,.8,.1),None),(112,(.8,.55,0),None),(136,(.85,.5,0),None),(142,(.6,.3,-.5),None),(147,(0,0,-1),None),(149,(.3,0,-.4),None),(152,(.1,0,1),None),(154,(.5,0,.2),None),(156,(0,0,-1),None),(158,(.3,0,-.4),None),(161,(.1,0,1),None),(165,(.4,-.2,.6),None),
    *[(f,(-.05,-1,0),(.03,-.06,1)) for f in range(170,182)],(185,(0,-.2,-1),None),(187,(.2,-.6,-.4),None),(190,None,None),(204,None,None),(208,(.1,-.4,-.8),None),(210,(.2,.1,-1),None),(211,(.2,.1,-1),None),(213,(.1,-.4,-.9),None),(218,(.2,-.3,-.9),None),(224,(0,-.5,-.8),None),(228,(-.3,-.8,-.2),None),(234,None,None),(257,None,None),(259,(.05,-1,-.4),(0,-.5,.85)),(261,(.05,-1,-.4),(0,-.5,.85)),(263,None,None),(276,None,None),(286,None,None),(291,(.1,0,1),None),(293,(.5,0,.2),None),(295,(0,0,-1),None),(298,(0,0,-1),None),(300,(.4,0,.2),None),(303,(.1,0,1),None),(309,(.1,0,1),None),(314,(.6,.3,.5),None),(322,(.85,.5,0),None),(360,(.85,.5,0),None)],
 L=[(80,None,None),(98,(-.5,.6,.5),None),(112,(-.4,.3,.8),None),(128,(-.15,0,1),None),(147,(-.15,0,1),None),(149,(-.5,0,.2),None),(151,(0,0,-1),None),(153,(-.4,0,0),None),(156,(-.1,0,1),None),(158,(-.5,0,.2),None),(160,(0,0,-1),None),(163,(0,0,-1),None),(167,(-.4,0,.3),None),(171,(-.15,0,1),None),(181,(-.15,0,1),None),(185,(.2,1,-.2),None),(188,(.2,.9,-.2),None),(191,None,None),(214,None,None),
    (220,(0,0,-1),'floor'),(229,(0,0,-1),'floor'),(233,None,None),(239,None,None),(242,(-.8,.4,.1),None),(248,(-.8,.4,.1),None),(253,None,None),(260,None,None),(264,(-.3,-.95,0),None),(267,(-.3,-.95,0),None),(270,None,None),(286,None,None),(290,(.3,.9,0),None),(293,(-.4,.2,.6),None),(295,(-.15,0,1),None),(299,(-.15,0,1),None),
    *[(f,(.05,-1,0),(-.05-.01*(f-302),-.06,1)) for f in range(301,310)],(313,(-.7,-.3,.5),None),(319,(-.4,-.1,.8),None),(326,(-.15,0,1),None),(360,(-.15,0,1),None)])
SLOPE=22; WRIST=62       # hand on the floor: heel of the hand higher than the fingers, wrist bent back at most (deg)
def pieces(s,r):
    w=np.array(r['W'+s],float); A=H.frame(s,w,np.array(r['F'+s])-np.array(r['E'+s])); return w,A
def apply(G,JR,fr,r,show=True):
    n=len(fr)
    for s in 'RL':
        w,A=pieces(s,r); fo='forearm'+s; Rf=G[fo][:,:3,:3]; ax=np.einsum('nij,j->ni',Rf,A[:,0]); pz=np.einsum('nij,j->ni',Rf,A[:,2]); X,ph,sw,lg=[],[],[],[]
        hinge=np.einsum('nij,j->ni',G['uparm'+s][:,:3,:3],np.array([-1.,0,0])); 
        for f,p,d in KEY[s]:
            i=int(f); x=ax[i]; X.append(f)
            if p is None: ph.append(0.); sw.append(np.zeros(3)); continue
            p=nz(np.array(p,float))
            if isinstance(d,str): h=nz(x*[1,1,0]); g=np.radians(SLOPE); d=h*np.cos(g)-np.array([0,0,1])*np.sin(g); p=np.array([0,0,-1.])*np.cos(g)-h*np.sin(g)
            q=p-(p@x)*x if d is None else None
            if d is None:
                if np.linalg.norm(q)<.25: ph.append(np.nan); sw.append(np.zeros(3)); continue
                ph.append(np.arctan2(np.cross(pz[i],nz(q))@x,pz[i]@nz(q))); sw.append(np.zeros(3))
            else:
                d=nz(np.array(d,float)); p=nz(p-(p@d)*d); c=np.cross(x,d); a=np.arctan2(np.linalg.norm(c),x@d); S=Ro.from_rotvec(nz(c)*a); q=S.inv().apply(p); q=nz(q-(q@x)*x); ph.append(np.arctan2(np.cross(pz[i],q)@x,pz[i]@q)); a=min(a,np.radians(WRIST if p[2]<-.5 else 78)); sw.append((nz(c)*a,Ro.from_rotvec(x*ph[-1])))
                Rr_=sw[-1][1].as_matrix()@Rf[i]; sw[-1]=Rr_.T@sw[-1][0]
        ph=np.array(ph); X=np.array(X,float); ok=np.isfinite(ph); ph[~ok]=np.interp(X[~ok],X[ok],ph[ok])
        # one branch: a forearm turns from palm up (180 here) over thumb up to palm down (0), never round the other way
        c0=np.radians(90 if s=='R' else -90); ph=(ph-c0+np.pi)%(2*np.pi)-np.pi+c0; P=PchipInterpolator(X,ph)(np.clip(fr,X[0],X[-1])); Sw=PchipInterpolator(X,np.array(sw,float))(np.clip(fr,X[0],X[-1]))
        if show: print('PALM turn deg',s,' '.join(f'{int(a)}:{np.degrees(b):.0f}' for a,b in zip(X,ph)))
        e=np.einsum('nij,j->ni',G[fo][:,:3,:3],JR[fo])+G[fo][:,:3,3]; T=Ro.from_rotvec(ax*(P*.5)[:,None]).as_matrix(); R1=T@Rf; G[fo][:,:3,:3]=R1; G[fo][:,:3,3]=e-np.einsum('nij,j->ni',R1,JR[fo])
        wp=np.einsum('nij,j->ni',R1,w)+G[fo][:,:3,3]; R2=Ro.from_rotvec(ax*(P*.5)[:,None]).as_matrix()@R1; R2=np.einsum('nij,njk->nik',R2,Ro.from_rotvec(Sw).as_matrix()); g=np.tile(np.eye(4),(n,1,1)); g[:,:3,:3]=R2; g[:,:3,3]=wp-np.einsum('nij,j->ni',R2,w); G['hand'+s]=g; JR['hand'+s]=w
def fingers(G,JR,PAR,BONES,fr,r):
    """finger bones for the whole clip"""
    for s in 'RL':
        w,A=pieces(s,r); T=H.fk(H.track(s,fr)); g=H.geo(); C=np.eye(4); C[:3,:3]=A; C[:3,3]=w; Ci=np.linalg.inv(C)
        for i,b in enumerate(H.BN): q='f'+b+s; BONES.append(q); PAR[q]='f'+H.PAR[b]+s if H.PAR[b] else 'hand'+s; JR[q]=w+A@g['J'][i].astype(float); G[q]=G['hand'+s]@(C@T[b]@Ci)
def mesh(s,r,pose=None):
    """vertices of the hand on the resting model; with a pose: as they are then, hand bone still at rest"""
    w,A=pieces(s,r); g=H.geo(); V=g['V'].astype(float)
    if pose is not None:
        T=H.fk(pose); V1=np.c_[V,np.ones(len(V))]; W=g['W']; V=W[:,-1:]*V1[:,:3]+sum(W[:,k:k+1]*(V1@T[b][0].T)[:,:3] for k,b in enumerate(H.BN))
    return w+V@A.T

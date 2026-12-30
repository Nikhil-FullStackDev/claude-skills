"""Arms and hands, every frame: elbow bend, turn of the forearm and wrist against its parent, speeds and one-frame twitches; frames where the angle seen in the picture leaves the marks. python anim/armphys.py [rig.npz]"""
import sys,numpy as np; sys.path.insert(0,'anim'); from rest import R; from marks import load; from scipy.spatial.transform import Rotation as Ro; r=dict(R)
z=np.load(sys.argv[1] if len(sys.argv)>1 else __import__('os').environ.get('RIGNPZ','anim/work/rig.npz')); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); ix={b:i for i,b in enumerate(B)}; n=len(G); M=load()
pt=lambda b,p:np.einsum('nij,j->ni',G[:,ix[b],:3,:3],np.asarray(p,float))+G[:,ix[b],:3,3]; nz=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
def twist(Q,ax):   # turn about axis ax inside rotation Q
    q=Ro.from_matrix(Q).as_quat(); return np.degrees(2*np.arctan2(q[:,:3]@ax,q[:,3])+np.pi)%360-180
for s in 'RL':
    S,E,F=pt('uparm'+s,r['S'+s]),pt('uparm'+s,r['E'+s]),pt('forearm'+s,r['F'+s]); u,v=nz(E-S),nz(F-E); bend=np.degrees(np.arccos(np.clip((u*v).sum(-1),-1,1)))
    rel=lambda a,b:np.einsum('nji,njk->nik',G[:,ix[a],:3,:3],G[:,ix[b],:3,:3]); ax=nz(np.array(r['F'+s])-np.array(r['E'+s])); tw=twist(rel('uparm'+s,'forearm'+s),ax); wr=np.degrees(Ro.from_matrix(rel('forearm'+s,'hand'+s)).magnitude())
    C=G[:,ix['chest'],:3,:3]; uc=np.einsum('nji,nj->ni',C,u); vc=np.einsum('nji,nj->ni',C,v); stp=lambda a:np.r_[0,np.degrees(np.arccos(np.clip((a[1:]*a[:-1]).sum(-1),-1,1)))]
    j2=lambda a:np.r_[0,np.abs(np.diff(a,2)),0]; du,dv=stp(uc),stp(vc); wt=np.r_[0,np.abs((np.diff(tw)+180)%360-180)]
    # there and back within two frames = a twitch
    def tw2(a): d1=a[1:-1]-a[:-2]; d2=a[2:]-a[1:-1]; c=(d1*d2).sum(-1)/np.maximum(np.linalg.norm(d1,axis=-1)*np.linalg.norm(d2,axis=-1),1e-9); return np.r_[0,np.where((c<-.3),np.minimum(np.linalg.norm(d1,axis=-1),np.linalg.norm(d2,axis=-1)),0),0]
    tf=tw2(vc); te=tw2(uc)
    # hinge: the elbow must bend towards the front of the upper arm
    hx=np.einsum('nij,j->ni',G[:,ix['uparm'+s],:3,:3],np.array([-1.,0,0])); hs=(nz(np.cross(u,v)+1e-9)*hx).sum(-1); L=lambda m:[int(f) for f in np.nonzero(m)[0] if f>=62]
    print('--',s,'elbow bend deg 5/50/95%%: %.0f %.0f %.0f'%tuple(np.percentile(bend[62:],[5,50,95])),'| over 145:',L(bend>145))
    print('  elbow hinge sideways or backwards (bend>25):',[(f,round(float(hs[f]),1)) for f in L((bend>25)&(hs<.5))])
    print('  forearm twist deg: max',int(np.abs(tw[62:]).max()),'over 80:',L(np.abs(tw)>80),'| twist step over 60:',[(f,int(wt[f])) for f in L(wt>60)])
    print('  wrist bend max',int(wr[62:].max()),'over 60:',L(wr>60))
    print('  step over 75 deg/frame: upper',[(f,int(du[f])) for f in L(du>75)],'fore',[(f,int(dv[f])) for f in L(dv>75)])
    print('  there-and-back twitch: upper',[(f,round(float(te[f]),2)) for f in L(te>.35)],'fore',[(f,round(float(tf[f]),2)) for f in L(tf>.35)])

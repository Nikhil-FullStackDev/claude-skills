"""body.py [rig.npz] : anatomy and balance of the legs in 3D, every frame 62-360 (fast, numpy only)."""
import sys,numpy as np
from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; H=z['heads'].astype(float); G=z['G'].astype(float); u=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
R=lambda b:G[:,B.index(b),:3,:3]
def pt(b,p): i=B.index(b); return np.einsum('nij,j->ni',G[:,i,:3,:3],p)+G[:,i,:3,3]
h=lambda b:H[B.index(b)]
F=range(62,361)
def runs(v,lim):
    o=[]
    for f in F:
        if v[f]>lim:
            if o and f-o[-1][1]<=1: o[-1][1]=f; o[-1][2]=max(o[-1][2],v[f])
            else: o.append([f,f,v[f]])
    return ' '.join(f'{a}-{b}:{m:.0f}' for a,b,m in o) or 'none'
def twist(M,ax):
    q=Ro.from_matrix(M).as_quat(); return np.degrees(2*np.arctan2(q[:,:3]@ax,q[:,3])+np.pi)%360-180
hip=(pt('pelvis',h('thighL'))+pt('pelvis',h('thighR')))/2; foot={}
for s in 'RL':
    t,k,a='thigh'+s,'shin'+s,'foot'+s; toe=h(a)+np.array([0,-.15,-(h(a)[2]-.02)]); foot[s]=(pt(a,h(a)),pt(a,toe))
    print(s,'hip off socket cm >2:',runs(100*np.linalg.norm(pt(t,h(t))-pt('pelvis',h(t)),axis=1),2)); print('  knee gap cm >2:',runs(100*np.linalg.norm(pt(k,h(k))-pt(t,h(k)),axis=1),2))
    D=np.einsum('nji,njk->nik',R(k),R(a)); fw=D@np.array([0,-1.,0]); fl=np.degrees(np.arcsin(np.clip(fw[:,2],-1,1))); print('  ankle bent up >45:',runs(fl,45),'| pointed >55:',runs(-fl,55))
    bend=np.degrees(np.arccos(np.clip((R(t)@np.array([0,0,1.])*(R(k)@np.array([0,0,1.]))).sum(1),-1,1))); tw=np.abs(twist(np.einsum('nji,njk->nik',R(t),R(k)),np.array([0,0,1.])))
    print('  shin twist >20 while knee under 40:',runs(np.where(bend<40,tw,0),20)); print('  knee bend >150:',runs(bend,150))
    v=np.r_[0,np.linalg.norm(np.diff(foot[s][1][:,:2],axis=0),axis=1)*100]; print('  toe slide cm >6 with toe on floor:',' '.join(f'{f}:{v[f]:.0f}' for f in F if v[f]>6 and max(foot[s][1][f,2],foot[s][1][f-1,2])<.06) or 'none')
print('hips to feet, + = feet nearer the camera, cm: frame hip->R hip->L'); print(' '.join(f"{f}:{100*(hip[f,1]-foot['R'][0][f,1]):.0f}/{100*(hip[f,1]-foot['L'][0][f,1]):.0f}" for f in [*range(148,163,3),*range(231,236),*range(266,276)]))

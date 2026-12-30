"""How the force travels, in 3D. python anim/force.py [rig.npz]
Per frame and arm: how far the fist and the elbow are in front (+) of the shoulder line, cm, in the chest's own forward direction; elbow bend; chest and hip turn (deg)."""
import sys,numpy as np
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; H=z['heads'].astype(float); G=z['G'].astype(float)
R=lambda b:G[:,B.index(b),:3,:3]
def pt(b,p=None): i=B.index(b); return np.einsum('nij,j->ni',G[:,i,:3,:3],H[i] if p is None else p)+G[:,i,:3,3]
u=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True); yaw=lambda b:np.degrees(np.unwrap(np.arctan2(R(b)[:,1,0],R(b)[:,0,0])))
def data():
    o={}
    for s in 'RL':
        S,E,W=pt('uparm'+s),pt('forearm'+s),pt('hand'+s); c=R('chest'); fw=-c[:,:,1]; a,b=u(E-S),u(W-E)
        o[s]=dict(fist=100*((W-S)*fw).sum(1),elbow=100*((E-S)*fw).sum(1),out=100*np.linalg.norm(W-S,axis=1),bend=np.degrees(np.arccos(np.clip((a*b).sum(1),-1,1))),wz=100*W[:,2],cam=100*(S[:,1]-W[:,1]))
    return o
if __name__=='__main__':
    d=data(); yc,yp=yaw('chest'),yaw('pelvis')
    print('frame | R fist fwd, to camera, elbow fwd, bend | L same | chest turn, hip turn')
    for f in [*range(140,186),*range(276,316)]: print(f,'|',*['%4d %4d %4d %4d |'%(d[s]['fist'][f],d[s]['cam'][f],d[s]['elbow'][f],d[s]['bend'][f]) for s in 'RL'],'%4d %4d'%(yc[f],yp[f]))
    print('L hand height cm 217-231:',d['L']['wz'][217:232].round(0).astype(int).tolist())

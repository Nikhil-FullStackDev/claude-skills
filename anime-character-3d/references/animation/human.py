"""Is every joint inside what a trained person can do? Angles in the parent's own frame, every frame. python anim/human.py [npz] [first last]
hip: flexion (+ forward), abduction (+ out to the side), turn of the thigh about its length (+ knee outwards); waist = chest against pelvis (turn, side bend); foot = turn of the standing foot against the pelvis; ankle bend from square."""
import sys,numpy as np; sys.path.insert(0,'anim')
from scipy.spatial.transform import Rotation as Ro
from rest import R as RR; r=dict(RR)
P=sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'; a,b=(int(sys.argv[2]),int(sys.argv[3])) if len(sys.argv)>3 else (62,360)
z=np.load(P); B=[str(x) for x in z['bones']]; G=z['G'].astype(float); g=lambda n:G[:,B.index(n),:3,:3]; nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
yaw=lambda R:np.degrees(np.unwrap(np.arctan2(-R[:,0,1]*-1,R[:,1,1]*1)))      # turn of the body's y axis
def yw(R): v=np.einsum('nij,j->ni',R,np.array([0,-1.,0])); return np.degrees(np.unwrap(np.arctan2(v[:,0],-v[:,1])))
wr=lambda d:(d+180)%360-180
loc=lambda A,C:np.einsum('nji,njk->nik',A,C); O={}
pe,ch=g('pelvis'),g('chest'); q=loc(pe,ch); O['waist turn']=wr(yw(ch)-yw(pe)); O['waist side']=np.degrees(np.arcsin(np.clip(q[:,0,2],-1,1))); O['waist fwd']=np.degrees(np.arcsin(np.clip(-q[:,1,2],-1,1)))
O['trunk lean']=np.degrees(np.arccos(np.clip(ch[:,2,2],-1,1))); O['pelvis tilt']=np.degrees(np.arccos(np.clip(pe[:,2,2],-1,1)))
for s,o in(('R',-1),('L',1)):
    t0,t1=nz(r['K'+s]-r['Q'+s]),nz(r['A'+s]-r['K'+s]); T=loc(pe,g('thigh'+s)); d=T@t0
    O['flex'+s]=np.degrees(np.arctan2(-d[:,1],-d[:,2])); O['abd'+s]=np.degrees(np.arcsin(np.clip(o*d[:,0],-1,1)))
    import anatomy; e_,m_=anatomy.reach(d,s); O['lift'+s]=e_; O['over'+s]=e_-m_
    dn=np.array([0,0,-1.]); ax=np.cross(np.broadcast_to(t0,d.shape),d); w=1+d@t0; f0=np.array([0,-1.,0]); f0=nz(f0-(f0@t0)*t0); pr=f0+np.cross(ax,f0)+np.cross(ax,np.cross(ax,f0))/np.maximum(w,.05)[:,None]; ac=T@f0; O['turn'+s]=o*np.degrees(np.arctan2((np.cross(pr,ac)*d).sum(-1),(pr*ac).sum(-1)))
    S=loc(g('thigh'+s),g('shin'+s)); O['knee'+s]=np.degrees(np.arccos(np.clip((S@t1)@t0,-1,1))); O['shinturn'+s]=np.degrees(np.arctan2((np.cross(np.broadcast_to(f0,ac.shape),S@f0)@t1),(S@f0)@f0))
    F=loc(g('shin'+s),g('foot'+s)); O['ankle'+s]=np.degrees(Ro.from_matrix(F).magnitude()); O['foot-pelvis'+s]=o*wr(yw(g('foot'+s))-yw(pe))
LIM={'waist turn':(-50,50),'waist side':(-35,35),'waist fwd':(-30,75),**{k+s:v for s in 'RL' for k,v in dict(over=(-999,0),turn=(-45,60),knee=(0,150),ankle=(0,60)).items()}}
if __name__=='__main__':
    if len(sys.argv)>3:
        K=['waist turn','waist side','pelvis tilt','trunk lean']+[k+s for s in 'RL' for k in('flex','abd','lift','over','turn','knee','shinturn','ankle','foot-pelvis')]; print('frame pelvisYaw',*[k.replace(' ','_') for k in K]); Y=yw(pe)
        for f in range(a,b+1): print(f,round(Y[f]),*[round(O[k][f]) for k in K])
    n=0
    for k,(lo,hi) in LIM.items():
        v=O[k]; c=[(f,round(v[f])) for f in range(a,b+1) if v[f]<lo-.5 or v[f]>hi+.5]; n+=len(c)
        if c: print('OUT',k,(lo,hi),len(c),'frames',c[:26])
    print('joints outside human range:',n,'in frames',a,b)

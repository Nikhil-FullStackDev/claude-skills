"""He looks at what he hits. The clip's camera sits low (0.55 m) and close: a face copied from the picture looks into that lens, which is 20-35 deg downwards, and past the target in the kicks.
AIM: first and last frame of a strike and where its target lies, seen from the eyes: (frame, yaw, pitch) in deg, yaw + = image right, 0 = towards the clip camera. gazecheck.py measures it.
The face is on the target a moment before the blow and leaves it afterwards; the neck never turns further than NECK against the chest."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro
AIM=[[(145,1,-13),(157,-1,-14),(167,0,-13),(170,-4,-13),(180,-6,-13)],[(187,-28,-10),(190,-28,-5),(195,-30,-7)],[(205,42,-3),(206,10,0),(207,2,1),(209,-8,1)],
     [(221,0,-22),(224,1,-24),(226,8,-25),(227,24,-25),(228,50,-26)],[(240,32,-14),(243,29,-13),(246,33,-15)],[(260,2,-12),(262,2,-13),(264,7,-12),(265,11,-13),(266,24,-15)],[(284,2,-14),(292,2,-13),(298,4,-14),(312,1,-14)]]
RAMP={0:(4,4),1:(3,3),2:(1,2),3:(3,1),4:(3,3),5:(3,2),6:(6,10)}; NECK=54.
ang=lambda v:(np.degrees(np.arctan2(v[:,0],-v[:,1])),np.degrees(np.arctan2(v[:,2],np.hypot(v[:,0],v[:,1])))); wr=lambda a:(a+180)%360-180; ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
def aim(fr,Rh,Rc,show=True):
    y0,p0=ang(-Rh[:,:,1]); dy=np.zeros(len(fr)); p=np.where(p0<0,p0*.55,p0)
    for k,A in enumerate(AIM):
        A=np.array(A,float); a,b=A[0,0],A[-1,0]; r0,r1=RAMP[k]; w=ss(np.minimum((fr-a)/(r0+1)+1,(b-fr)/(r1+1)+1)); ty=np.interp(fr,A[:,0],A[:,1]); tp=np.interp(fr,A[:,0],A[:,2]); dy=dy+w*wr(ty-y0); p=p+w*(tp-p)
    yc,_=ang(-Rc[:,:,1]); t=wr(y0+dy-yc); lim=NECK*np.tanh(np.abs(t)/NECK*1.0); free=NECK*.72; t2=np.where(np.abs(t)>free,np.sign(t)*(free+(NECK-free)*np.tanh((np.abs(t)-free)/(NECK-free))),t); t2=np.where(np.abs(t)<=np.abs(wr(y0-yc)),t,t2); dy=dy+(t2-t)
    R1=Ro.from_rotvec(np.radians(dy)[:,None]*np.array([0,0,1.])).as_matrix()@Rh; y,q=ang(-R1[:,:,1]); lat=np.stack([np.cos(np.radians(y)),np.sin(np.radians(y)),0*y],1); R2=Ro.from_rotvec(np.radians(q-p)[:,None]*lat).as_matrix()@R1
    # less tilt of the head to the side while he aims
    f=-R2[:,:,1]; side=np.cross(f,np.array([0,0,1.])); side/=np.maximum(np.linalg.norm(side,axis=1,keepdims=True),1e-9); upv=np.cross(side,f); z=R2[:,:,2]; ti=np.arctan2((z*side).sum(1),(z*upv).sum(1)); R3=Ro.from_rotvec(f*(ti*.35*(1 if True else 0))[:,None]).as_matrix()@R2
    z3=R3[:,:,2]; t3=np.arctan2((z3*side).sum(1),(z3*upv).sum(1)); bad=np.abs(t3)>np.abs(ti)+1e-6; R3[bad]=(Ro.from_rotvec(f*(-ti*.35)[:,None]).as_matrix()@R2)[bad]
    if show: y4,p4=ang(-R3[:,:,1]); print('GAZE turned at most %.0f deg sideways (at %d), %.0f deg up; neck turn in the strikes at most %.0f'%(np.abs(dy)[62:].max(),62+np.abs(dy)[62:].argmax(),(p4-p0)[62:].max(),np.abs(wr(y4-yc))[62:].max()))
    return R3
def target():
    """frame -> (yaw, pitch) for gazecheck.py"""
    o={}
    for A in AIM:
        A=np.array(A,float)
        for f in range(int(A[0,0]),int(A[-1,0])+1): o[f]=(np.interp(f,A[:,0],A[:,1]),np.interp(f,A[:,0],A[:,2]))
    return o

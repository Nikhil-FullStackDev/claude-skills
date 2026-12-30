"""The reason copied motion looks robotic: single frames in which a joint turns one way and straight back (a reading error of one frame), 20-70 deg. The eye sees a twitch.
Only those frames are changed: a joint that reverses within one frame is drawn towards the middle of its neighbours, a few rounds. Legs that stand on the floor and the hips are left alone. Local rotations, then the chain is put together again."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro
from walk import STAND
LIMB=['chest','head']+[b+s for s in 'RL' for b in('uparm','forearm','hand','thigh','shin','foot')]
def pops(R):
    w=Ro.from_matrix(np.einsum('nji,njk->nik',R[:-1],R[1:])).as_rotvec(); a,b=w[:-1],w[1:]; la,lb=[np.linalg.norm(v,axis=1) for v in(a,b)]; m=np.zeros(len(R)); m[1:-1]=np.degrees(np.minimum(la,lb)*np.clip(-(a*b).sum(1)/np.maximum(la*lb,1e-9),0,1)); return m
def apply(G,JR,PAR,fr,names=LIMB,rounds=8,free=False,show=True):
    done={}; n=len(fr)
    def par(b):
        p=PAR.get(b)
        while p and p not in G: p=PAR.get(p)
        return p
    order=[]; 
    def add(b):
        if b in order: return
        p=par(b); p and add(p); order.append(b)
    [add(b) for b in list(G)]
    inv=lambda M:np.linalg.inv(M); Lo={b:(inv(G[par(b)])@G[b] if par(b) else G[b].copy()) for b in order}; log=[]
    for b in names:
        if b not in Lo: continue
        keep=np.ones(n)
        if b[:-1] in('thigh','shin','foot') and not free:
            for x,y,s,_ in STAND:
                if s==b[-1]: keep[(fr>=x)&(fr<=y)]=0
            if b in('thighR','shinR'): keep[np.isin(fr,(241,242,243,261,262,263,264))]=0      # the top of a kick really does whip out and back
            if b[-1]=='R': keep[(fr>=231)&(fr<=235)]=1      # rising out of the sweep: the foot is still turning into its place
        R=Lo[b][:,:3,:3].copy(); h=np.array(JR[b],float); c=np.einsum('nij,j->ni',R,h)+Lo[b][:,:3,3]; m0=pops(R)
        for _ in range(rounds):
            m=pops(R)*keep; al=.5*np.clip((m-4)/10,0,1); i=np.nonzero(al>0)[0]
            if not len(i): break
            A=Ro.from_matrix(R[i-1]); mid=A*Ro.from_rotvec((A.inv()*Ro.from_matrix(R[i+1])).as_rotvec()*.5); X=Ro.from_matrix(R[i]); R[i]=(X*Ro.from_rotvec((X.inv()*mid).as_rotvec()*al[i][:,None])).as_matrix()
        Lo[b][:,:3,:3]=R; Lo[b][:,:3,3]=c-np.einsum('nij,j->ni',R,h); m1=pops(R); log.append(f'{b} {m0[62:].max():.0f}>{(m1*keep)[62:].max():.0f}')
    for b in order: done[b]=done[par(b)]@Lo[b] if par(b) else Lo[b]
    for b in order: G[b]=done[b]
    if show: print('DEPOP worst there-and-back deg before>after:',' '.join(log))

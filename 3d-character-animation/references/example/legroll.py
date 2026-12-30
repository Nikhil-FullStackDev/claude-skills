"""Straight kicking leg in the jump kicks: roll the whole leg about its own line so the boot can point as drawn (boots.py). Joints do not move."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro
def size(fr): return np.interp(fr,[240,241,244,247,261,262,265,268,270],[1,.87,.87,1,1,.86,.86,.9,1])      # boot close to the lens: drawn smaller in the clip than true perspective gives
def apply(G,JR,fr):
    """The turn a boot needs against its shin is taken by the hip when the leg is straight (a straight knee does not twist): thigh and shin roll about their own line, joints stay."""
    import boots,anatomy; nz=lambda v:v/max(np.linalg.norm(v),1e-9); at=lambda b,p,i:G[b][i,:3,:3]@p+G[b][i,:3,3]; o=[]
    for s in 'RL':
        th,ax={},{}
        for i,f in enumerate(fr):
            if f not in boots.KEY[s]: continue
            q,k,a=at('thigh'+s,JR['thigh'+s],i),at('shin'+s,JR['shin'+s],i),at('foot'+s,JR['foot'+s],i); d,e=nz(k-q),nz(a-k); be=np.degrees(np.arccos(np.clip(d@e,-1,1))); w=np.clip((74-be)/30,0,1); ax[i]=(q,k,d,e)
            tw=boots.split(s,G['shin'+s][i,:3,:3].T@boots.target(s,f,G['shin'+s][i,:3,:3]))[0]*(1 if s=='L' else -1); x=np.radians(np.sign(tw)*max(abs(tw)-6,0))*w*-1       # + about the shin line (pointing down) = - about up
            Rp=G['pelvis'][i,:3,:3]; t0=nz(np.array(JR['shin'+s])-np.array(JR['thigh'+s])); f0=np.array([0,-1.,0]); f0=nz(f0-(f0@t0)*t0); Rt=G['thigh'+s][i,:3,:3]
            tn=lambda v:float(anatomy.turn((Rp.T@(Ro.from_rotvec(d*v).as_matrix()@Rt@t0))[None],(Rp.T@(Ro.from_rotvec(d*v).as_matrix()@Rt@f0))[None],t0,s)[0])
            while abs(x)>.02 and not -45<=tn(x)<=60 and abs(tn(x))>abs(tn(0)): x*=.9
            th[i]=x
        for i,(q,k,d,e) in ax.items():
            v=.5*th[i]+.25*(th.get(i-1,th[i])+th.get(i+1,th[i])); o.append((s,int(fr[i]),round(np.degrees(v))))
            for b,c,l in(('thigh'+s,q,d),('shin'+s,k,e)): R=Ro.from_rotvec(l*v).as_matrix(); G[b][i,:3,:3]=R@G[b][i,:3,:3]; G[b][i,:3,3]=c+R@(G[b][i,:3,3]-c)
    print('LEGROLL',[x for x in o if abs(x[2])>4])

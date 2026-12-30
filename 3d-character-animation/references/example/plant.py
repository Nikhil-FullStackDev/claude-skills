"""The hand that carries him in the sweep: palm on the floor and in one place. The arm solve only comes near (a few cm), so shoulder and floor are taken as fixed and the elbow is solved between them.
Called in rig.py after the body stands on the floor."""
import os,numpy as np
from scipy.spatial.transform import Rotation as Ro
nz=lambda v:v/max(np.linalg.norm(v),1e-9)
HOLD=dict(L=(221,228,'footL'))       # first, last frame of contact; the foot he turns on (the view pans, so the hand stays put against that foot)
def hand(G,JR,fr,ms,r):
    import handaim,handpose
    for s,(a,b,ft) in HOLD.items():
        up,fo,ha='uparm'+s,'forearm'+s,'hand'+s; ix=[int(np.where(fr==f)[0][0]) for f in range(a-2,b+3)]; at=lambda n,p,i:G[n][i,:3,:3]@p+G[n][i,:3,3]
        Tk=handpose.track(s,fr); VV={i:handaim.mesh(s,r,Tk[i]) for i in ix}; W={i:at(ha,JR[ha],i) for i in ix}; toe=JR[ft]+np.array([0,-.12,-JR[ft][2]]); B={i:at(ft,toe,i) for i in ix}; core=[i for i in ix if a<=fr[i]<=b]; off=np.median([(W[i]-B[i])[:2] for i in core],0); out=[]
        for i in ix:
            w=np.interp(fr[i],[a-2,a,b,b+2],[0,1,1,0]); V=VV[i]; low=(V@G[ha][i,:3,:3].T+G[ha][i,:3,3])[:,2].min(); T=W[i].copy(); T[2]-=low; T[:2]=B[i][:2]+off; T=W[i]+(T-W[i])*w
            S=at(up,JR[up],i); E=at(fo,JR[fo],i); l1,l2=np.linalg.norm(E-S),np.linalg.norm(W[i]-E); d=T-S; L=np.linalg.norm(d); lim=(l1+l2)*.997
            if L>lim: h=np.sqrt(max(lim**2-d[2]**2,0)); d[:2]*=h/max(np.linalg.norm(d[:2]),1e-9); T=S+d; L=np.linalg.norm(d)
            e=d/L; al=(l1*l1-l2*l2+L*L)/(2*L); p=E-S; p=nz(p-(p@e)*e); E2=S+e*al+p*np.sqrt(max(l1*l1-al*al,0))
            def turn(n,o,v0,v1,new): q=np.cross(nz(v0),nz(v1)); sn=np.linalg.norm(q); R=Ro.from_rotvec(q/max(sn,1e-9)*np.arctan2(sn,nz(v0)@nz(v1))).as_matrix(); G[n][i,:3,:3]=R@G[n][i,:3,:3]; G[n][i,:3,3]=new-G[n][i,:3,:3]@o
            turn(up,JR[up],E-S,E2-S,S); turn(fo,JR[fo],W[i]-E,T-E2,E2); G[ha][i,:3,3]=T-G[ha][i,:3,:3]@JR[ha]
            z=(V@G[ha][i,:3,:3].T+G[ha][i,:3,3])[:,2].min(); out.append(f'{fr[i]}:{100*low:.1f}>{100*z:.1f} (moved {100*np.linalg.norm(T-W[i]):.0f})')
        print('PALM height cm before>after',' '.join(out))

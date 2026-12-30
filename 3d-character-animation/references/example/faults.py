"""Per-frame motion faults measured on the final joints: body parts passing through each other, impossible joint angles, jumps"""
import numpy as np; z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']; fr=z['fr']; n=len(fr)
P=lambda b,p=None:np.einsum('nij,j->ni',G[:,B.index(b),:3,:3],H[B.index(b)] if p is None else p)+G[:,B.index(b),:3,3]
nz=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True); an=lambda a,b:np.degrees(np.arccos(np.clip((nz(a)*nz(b)).sum(-1),-1,1)))
def seg(a,b,c,d,k=9):
    s=np.linspace(0,1,k); A=a[:,None]+(b-a)[:,None]*s[None,:,None]; C=c[:,None]+(d-c)[:,None]*s[None,:,None]; return np.linalg.norm(A[:,:,None]-C[:,None],axis=-1).min((1,2))
def runs(m,v,worst=max):
    i=np.nonzero(m)[0]; g=np.split(i,np.nonzero(np.diff(i)>1)[0]+1) if len(i) else []; return [f"{fr[q[0]]}-{fr[q[-1]]} ({worst(v[q]):.0f})" for q in g]
hd=B.index('head'); hc=P('head',H[hd]+[0,-.01,.08]); ch0=P('chest',np.array([0,0.,1.18])); ch1=P('chest',np.array([0,0.,1.42])); pv=P('pelvis',np.array([0,0.,1.0]))
for s in 'RL':
    o=B.index('open'+s); isopen=z['scale'][:,o]>.5; w=P('hand'+s); f=P('forearm'+s); tip=w+nz(w-f)*.09; print('--',s)
    for nm,d in(('hand in head',.10+.035-np.linalg.norm(tip-hc,axis=-1)),('hand in chest',.095+.035-seg(w,tip,ch0,ch1)),('forearm in chest',.095+.04-seg(f,w,ch0,ch1)),('hand in waist/hips',.095+.035-seg(w,tip,pv,ch0))): print(nm,'cm deep:',runs(d>.02,d*100))
    e=an(f-P('uparm'+s),w-f); print('elbow folded past 150:',runs(e>150,e)); th,sh,ft=P('thigh'+s),P('shin'+s),P('foot'+s); k=an(sh-th,ft-sh); print('knee past 150:',runs(k>150,k))
    kn=np.einsum('nji,nj->ni',G[:,B.index('pelvis'),:3,:3],nz(np.cross(sh-th,ft-sh)))[:,0]; print('knee bends backwards:',runs((k>25)&(kn<-.2),-kn*100) , 'sideways', runs((k>30)&(np.abs(kn)<.35),k))
    an_=an(G[:,B.index('foot'+s),:3,2],-(ft-sh)); print('ankle past 55:',runs(an_>55,an_)); print('open',runs(isopen,isopen*1.))
    up=nz(tip-w)[:,2]; print('open-hand finger direction z:',[(int(fr[i]),round(float(up[i]),2)) for i in np.nonzero(isopen)[0][::4]])
a=seg(P('shinR'),P('footR'),P('shinL'),P('footL')); d=(.11-a)*100; print('shins crossing cm:',runs(d>2,d)); a=seg(P('forearmR'),P('handR'),P('forearmL'),P('handL')); d=(.09-a)*100; print('forearms crossing cm:',runs(d>2,d))
R=np.einsum('nji,njk->nik',G[:,B.index('chest'),:3,:3],G[:,hd,:3,:3]); yaw=np.degrees(np.arctan2(R[:,1,0],R[:,0,0])); print('head turned past 80 vs chest:',runs(np.abs(yaw)>80,np.abs(yaw)))
for b in B:
    if '_' in b: continue
    q=np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n',G[1:,B.index(b),:3,:3],G[:-1,B.index(b),:3,:3])-1)/2,-1,1))); r=runs(np.r_[False,q>75],np.r_[0,q]); 
    if r: print('turn >75deg in one frame',b,r)
print('--- of those turns, spin about own length (deg) vs change of direction:')
ch=dict(uparm='forearm',forearm='hand',thigh='shin',shin='foot')
for s in 'RL':
    for b,c in ch.items():
        ax=nz(H[B.index(c+s)]-H[B.index(b+s)]); R_=G[:,B.index(b+s),:3,:3]; d=R_@ax; o=[]
        for t in range(1,n):
            a,e_=d[t-1],d[t]; v=np.cross(a,e_); w=max(1+a@e_,1e-3); K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); Q=R_[t]@R_[t-1].T@(np.eye(3)+K+K@K/w).T; tw=np.degrees(np.arctan2((np.array([Q[2,1]-Q[1,2],Q[0,2]-Q[2,0],Q[1,0]-Q[0,1]])@e_),np.trace(Q)-1)); 
            if abs(tw)>60: o.append((int(fr[t]),int(abs(tw)),int(an(a,e_))))
        if o: print(b+s,o)

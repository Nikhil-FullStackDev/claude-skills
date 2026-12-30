"""Does an arm, hand, leg or the trunk go through the cloth? Every frame, on the cloth grids. python anim/clothhit.py [rig.npz]
cross: the bone's middle line passes through a cloth face (a limb sticks through). in: cloth nodes and face middles deeper than 1.5 cm inside the limb."""
import sys,numpy as np; sys.path.insert(0,'anim'); from rest import R; r=dict(R)
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']; n=len(G); ix={b:i for i,b in enumerate(B)}
pt=lambda b,p:np.einsum('nij,j->ni',G[:,ix[b],:3,:3],np.asarray(p,float))+G[:,ix[b],:3,3]
SEG={}
for s in 'RL':
    d=np.array(r['F'+s])-np.array(r['E'+s]); d=d/np.linalg.norm(d); W=np.array(r['W'+s])
    SEG['uparm'+s]=(pt('uparm'+s,r['S'+s]),pt('uparm'+s,r['E'+s]),.05); SEG['forearm'+s]=(pt('forearm'+s,r['E'+s]),pt('forearm'+s,W),.042); SEG['hand'+s]=(pt('hand'+s,W),pt('hand'+s,W+d*.11),.045)
    SEG['thigh'+s]=(pt('thigh'+s,r['Q'+s]),pt('thigh'+s,r['K'+s]),.075); SEG['shin'+s]=(pt('shin'+s,r['K'+s]),pt('shin'+s,r['A'+s]),.05)
SEG['trunk']=(pt('pelvis',r['P']),pt('chest',np.array(r['N'])-[0,0,.10]),.10)
def grid(nm,nr,nc): return np.stack([pt(f'{nm}_{i}_{j}',H[ix[f'{nm}_{i}_{j}']]) for i in range(nr) for j in range(nc)],1).reshape(n,nr,nc,3)
rep={}
for nm,nr,nc in(('Cape',10,7),('Tail',7,7),('Fr',6,3),('Si',5,2),('Rib',16,2)):
    Q=grid(nm,nr,nc); a,b,c,d=(Q[:,:-1,:-1],Q[:,:-1,1:],Q[:,1:,1:],Q[:,1:,:-1]); T=np.concatenate([np.stack([a,b,c],-2).reshape(n,-1,3,3),np.stack([a,c,d],-2).reshape(n,-1,3,3)],1); row=np.tile(np.repeat(np.arange(nr-1),nc-1),2)
    P=np.concatenate([Q[:,1:].reshape(n,-1,3),T[:,row>0].mean(2)],1)
    for k,(p,q,rad) in SEG.items():
        if nm in('Fr','Si') and k=='trunk' or nm=='Rib' and k=='trunk': continue
        dr=(q-p)[:,None]; e1,e2=T[:,:,1]-T[:,:,0],T[:,:,2]-T[:,:,0]; h=np.cross(np.broadcast_to(dr,e2.shape),e2); A=(e1*h).sum(-1); A=np.where(np.abs(A)<1e-12,1e-12,A); s_=p[:,None]-T[:,:,0]; u=(s_*h).sum(-1)/A; q_=np.cross(s_,e1); v=(np.broadcast_to(dr,q_.shape)*q_).sum(-1)/A; t=(e2*q_).sum(-1)/A
        X=((u>=0)&(v>=0)&(u+v<=1)&(t>=0)&(t<=1)&(row>0)[None]).any(1); ab=(q-p)[:,None]; w=np.clip(((P-p[:,None])*ab).sum(-1)/(ab*ab).sum(-1),0,1)[...,None]; D=np.linalg.norm(P-p[:,None]-w*ab,axis=-1); dep=(rad-D.min(1))*100
        rep[nm,k]=(X,dep)
def rng(b):
    f=np.nonzero(b)[0]; f=f[f>=62]; o=[]
    for i in f:
        if o and i-o[-1][1]<=1: o[-1][1]=i
        else: o.append([i,i])
    return ' '.join(f'{a}-{b}' if a!=b else str(a) for a,b in o)
tx=ti=0
for (nm,k),(X,dep) in rep.items():
    x=int(X[62:].sum()); i=int((dep[62:]>1.5).sum()); tx+=x; ti+=i
    if x or i: print(f'{nm:4s} {k:9s} through {x:3d} frames | inside {i:3d}, deepest {max(dep[62:].max(),0):4.1f} cm at {62+int(dep[62:].argmax())} | through: {rng(X)[:150]}')
anyx=np.any([X for (nm,k),(X,_) in rep.items() if nm!='Rib'],0); print('TOTAL limb-cloth pairs through',tx,'inside',ti,'| frames with a limb through cape, tail or panels',int(anyx[62:].sum()),'of',n-62)

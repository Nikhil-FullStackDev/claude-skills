"""Does a piece of cloth leave its place for one frame and come back? Distance of every cloth point from the middle of the frames before and after, in the frame of the bone it hangs from. python anim/clothjump.py [rig.npz]"""
import sys,numpy as np
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']
for nm,anc in(('Cape','chest'),('Tail','pelvis'),('Fr','pelvis'),('Si','pelvis')):
    I=[i for i,b in enumerate(B) if b.startswith(nm+'_')]; P=np.stack([np.einsum('nij,j->ni',G[:,i,:3,:3],H[i])+G[:,i,:3,3] for i in I],1); A=G[:,B.index(anc)]; L=np.einsum('nji,nmj->nmi',A[:,:3,:3],P-A[:,None,:3,3])
    d=np.linalg.norm(L[1:-1]-(L[:-2]+L[2:])/2,axis=-1); g=np.linalg.norm(L[2:]-L[:-2],axis=-1); q=np.percentile(d,85,axis=1); r=q/np.maximum(np.percentile(g,85,axis=1),.05); k=np.argsort(-q)[:9]
    print(nm,'there and back, cm (share of points beyond 85%); ratio above 1 = a flip:',[(int(i)+1,round(100*q[i]),round(float(r[i]),1)) for i in k])

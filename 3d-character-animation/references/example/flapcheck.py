"""Front and side coat panels: how far each row swings from where the thigh would carry it (deg) and how much it is stretched. python anim/flapcheck.py [rig.npz]"""
import sys,numpy as np
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; H=z['heads']; G=z['G'].astype(float); nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
for nm,nc,th in(('Fr',3,'thighR'),('Si',2,'thighL')):
    ix=[i for i,b in enumerate(B) if b.startswith(nm+'_')]; nr=len(ix)//nc; P0=H[ix]; X=np.einsum('nkij,kj->nki',G[:,ix][:,:,:3,:3],P0)+G[:,ix][:,:,:3,3]; X=X.reshape(-1,nr,nc,3); 
    f=lambda b:np.einsum('nij,mj->nmi',G[:,B.index(b),:3,:3],P0)+G[:,None,B.index(b),:3,3]
    g=f(th).reshape(-1,nr,nc,3); d,dg=np.diff(X,axis=1),np.diff(g,axis=1); an=np.degrees(np.arccos(np.clip((nz(d)*nz(dg)).sum(-1),-1,1))).max((1,2)); d0=np.linalg.norm(np.diff(P0.reshape(nr,nc,3),axis=0),axis=-1); st=(np.linalg.norm(d,axis=-1)/d0).max((1,2))
    print(nm,'swing deg: median %.0f 95%% %.0f max %.0f'%(np.median(an),np.percentile(an,95),an.max()),'over 80:',[(int(i),int(an[i])) for i in np.where(an>80)[0]],'| stretch max %.2f, over 1.3:'%st.max(),np.where(st>1.3)[0].tolist())

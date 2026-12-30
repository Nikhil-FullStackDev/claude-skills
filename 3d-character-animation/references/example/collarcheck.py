"""Every frame: does the head slide inside the collar, does the collar cut into head or neck, does its rim tremble? python anim/collarcheck.py [rig.npz]"""
import sys,numpy as np; sys.path.insert(0,'anim'); from rest import R; import collar as CO
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); ms=np.load('anim/work/mesh.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); h,c,k=(G[:,B.index(b)] for b in('head','chest','collar')); H0=np.array(dict(R)['H'],float); n=len(G)
at=lambda M,p:np.einsum('nij,j->ni',M[:,:3,:3],p)+M[:,:3,3]
def inn(M,w): return np.einsum('nji,nj->ni',M[:,:3,:3],w-M[:,:3,3])
w=at(h,H0)
for nm,M in(('collar fixed to the chest (before)',c),('collar following (now)',k)):
    q=inn(M,w); q=(q-np.median(q[62:143],0))*100; d=np.linalg.norm(q,axis=1); print(nm,'| head shift inside it, cm: calm 95%% %.1f | action median %.1f 95%% %.1f max %.1f at %d'%(np.percentile(d[62:143],95),np.median(d[143:313]),np.percentile(d[143:313],95),d.max(),d.argmax()))
P,F,m,wt=CO.collar(); P=P.astype(float)
S=wt[None,:,None]*(np.einsum('nij,vj->nvi',k[:,:3,:3],P)+k[:,None,:3,3])+(1-wt)[None,:,None]*(np.einsum('nij,vj->nvi',c[:,:3,:3],P)+c[:,None,:3,3])
V=ms['Head'].astype(float); o=V.mean(0); dirs=lambda X:(((np.arctan2(X[...,0],-X[...,1])+np.pi)/(2*np.pi)*48).astype(int)%48,((np.arccos(np.clip(X[...,2]/np.maximum(np.linalg.norm(X,axis=-1),1e-9),-1,1))/np.pi)*24).astype(int).clip(0,23))
Rm=np.zeros((48,24)); a,b=dirs(V-o); np.maximum.at(Rm,(a,b),np.linalg.norm(V-o,axis=1)); Rm=np.where(Rm==0,np.median(Rm[Rm>0]),Rm)
L=np.einsum('nji,nvj->nvi',h[:,:3,:3],S-h[:,None,:3,3])-o; a,b=dirs(L); dep=(Rm[a,b]-np.linalg.norm(L,axis=-1))*100; dep=np.where(L[...,2]<V[:,2].min()-o[2],-9,dep).max(1)
bad=np.nonzero(dep>.5)[0]; print('collar inside the head by more than 0.5 cm in',len(bad),'frames',[(int(f),round(float(dep[f]),1)) for f in bad][:40])
tip=S[:,np.argmax(P[:,0]*1.+P[:,2]*.2-P[:,1]*.3)]; t=inn(c,tip)*100; j=np.linalg.norm(np.diff(t,2,axis=0),axis=1); print('collar tip against chest, change of speed cm/frame2: calm max %.2f | action median %.2f 95%% %.2f max %.2f at %d'%(j[62:141].max(),np.median(j[142:311]),np.percentile(j[142:311],95),j[142:311].max(),142+j[142:311].argmax()+1))

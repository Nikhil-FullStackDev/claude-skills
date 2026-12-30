"""Cape and coat tail against the marked hem corners, and jumps of the hem. python anim/clothcheck.py"""
import numpy as np,sys; sys.path.insert(0,'anim'); from cape_marks import hems,T
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; H=z['heads']; G=z['G'].astype(float); f,g=z['f'].astype(float),z['g'].astype(float); hm=hems(np.arange(361)); K=[int(l.split(':')[0]) for l in T.splitlines()]
for nm,r in(('Cape',9),('Tail',6)):
    E=[];W=[]
    for k,c in enumerate((0,6)):
        i=B.index(f'{nm}_{r}_{c}'); p=G[:,i,:3,:3]@H[i]+G[:,i,:3,3]; d=3.5+p[:,1]; q=np.stack([384+f*p[:,0]/d,g-f*(p[:,2]-.0)/d*1-0],1); q[:,1]=g-f*.55/3.5-f*(p[:,2]-.55)/d; W.append(p); E.append(np.linalg.norm(q-hm[nm][:,k],axis=1)/f*3.5/1.8*100)
    E=np.array(E)[:,K]; j=np.linalg.norm(np.diff(np.array(W),3,axis=1),axis=-1).max(0)*100
    print(nm,'hem corners off the clip, %% of height: median %.1f mean %.1f max %.1f'%(np.median(E),E.mean(),E.max()),'| worst',[(K[i],int(E[:,i].max())) for i in np.argsort(-E.max(0))[:12]],'| jerk cm worst',[(int(i)+1,int(j[i])) for i in np.argsort(-j)[:6]])

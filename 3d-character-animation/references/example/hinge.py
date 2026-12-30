"""Bends no body can do, every frame: knee/elbow bend and the way it folds, against the frames either side. python anim/hinge.py [rig.npz]
A joint that is folded in one frame only, or a shin/forearm that swings out and back, shows as a detour: path f-1>f>f+1 much longer than f-1>f+1."""
import sys,numpy as np
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads'].astype(float); W=z['walk'] if 'walk' in z.files else None
P=lambda n:np.einsum('fij,j->fi',G[:,B.index(n),:3,:3],H[B.index(n)])+G[:,B.index(n),:3,3]; u=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True); an=lambda a,b:np.degrees(np.arccos(np.clip((a*b).sum(-1),-1,1)))
pe=G[:,B.index('pelvis'),:3,:3]
for s in 'LR':
    for nm,(a,b,c) in {'leg':('thigh','shin','foot'),'arm':('uparm','forearm','hand')}.items():
        n=[next((x for x in(k+s,k+'_'+s) if x in B),None) for k in(a,b,c)]
        if None in n: print('bones?',n,B[:40]); continue
        h,k,e=[P(x) for x in n]; t,q=u(k-h),u(e-k); bend=an(t,q)
        for lab,v in((nm+' upper',t),(nm+' lower',q)):
            st=an(v[1:],v[:-1]); jp=an(v[2:],v[:-2]); d=st[:-1]+st[1:]-jp; o=np.where(d>25)[0]+1; print(s,lab,'detour >25:',[(int(f),int(d[f-1]),'bend',bend[f-1:f+2].astype(int).tolist()) for f in o if f>=62])

"""Does the standing foot stay on its spot? Drift of the ball of the foot on the floor, cm, while the sole is down. python anim/slide.py [npz]"""
import sys,numpy as np; sys.path.insert(0,'anim'); from rest import R as RR; r=dict(RR)
z=np.load(sys.argv[1] if len(sys.argv)>1 else __import__('os').environ.get('RIGNPZ','anim/work/rig.npz')); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); w=z['walk'] if 'walk' in z.files else np.zeros((361,2)); G[:,:,:2,3]+=w[:,None]; ms=np.load('anim/work/mesh.npz')
for s in 'RL':
    b=B.index('foot'+s); k='Sole_'+('L' if s=='R' else 'R'); S=ms[k][::7]; W=np.einsum('fij,vj->fvi',G[:,b,:3,:3],S)+G[:,b,None,:3,3]; low=W[...,2].min(1); T=np.array(r['T'+s]); A=np.array(r['A'+s]); p=A*.35+T*.65; P=(np.einsum('fij,j->fi',G[:,b,:3,:3],p)+G[:,b,:3,3])*100; up=P[:,2]-P[100,2]
    dn=(low<.02)&(up<5); o=[]; f=62
    while f<361:
        if dn[f]:
            e=f
            while e+1<361 and dn[e+1]: e+=1
            v=np.linalg.norm(np.diff(P[f:e+1,:2],axis=0),axis=1) if e>f else np.zeros(1); o.append(f'{f}-{e}: total {v.sum():.0f}, net {np.linalg.norm(P[e,:2]-P[f,:2]):.0f}, fastest {v.max():.1f} at {f+1+int(v.argmax())}'); f=e
        f+=1
    print(s,' | '.join(o))

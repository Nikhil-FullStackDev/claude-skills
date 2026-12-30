"""legcheck.py [rig.npz] : both legs, every frame. bend3 = knee bend of the model in 3D, bend2 = bend seen in the picture at the marked joints (clip) or the model where unmarked.
A straight-looking leg with a big bend3 is folded in depth. Also knee/ankle speed jumps (cm per frame change) and leg length seen / possible."""
import sys,numpy as np; sys.path.insert(0,'anim'); from marks import load,J as MJ
z=np.load(sys.argv[1] if len(sys.argv)>1 and sys.argv[1].endswith('.npz') else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; H=z['heads']; G=z['G'].astype(float); f_,g_=z['f'].astype(float),z['g'].astype(float)
K=load(); mi={j:k for k,j in enumerate(MJ)}
def jt(b): i=B.index(b); return np.einsum('nij,j->ni',G[:,i,:3,:3],H[i])+G[:,i,:3,3]
def pr(P): d=3.5+P[:,1]; hz=g_-f_*.55/3.5; return np.stack([384+f_*P[:,0]/d,hz+f_*(.55-P[:,2])/d],1)
def ang(a,b): return np.degrees(np.arccos(np.clip((a*b).sum(-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-9),-1,1)))
R={}
for s in 'RL':
    Q,N,A=[jt(b+s) for b in('thigh','shin','foot')]; q,n,a=pr(Q),pr(N),pr(A); b3=ang(N-Q,A-N); b2=ang(n-q,a-n); seen=np.zeros(len(b3),bool)
    for f in K:
        p=K[f]['p']; k,c=p[mi['K'+s]],p[mi['A'+s]]
        if not np.isnan(np.r_[k,c]).any(): b2[f]=ang(k-q[f],c-k); seen[f]=True
    v=np.linalg.norm(np.diff(A,n=2,axis=0,prepend=A[:1],append=A[-1:]),axis=1)*100; vk=np.linalg.norm(np.diff(N,n=2,axis=0,prepend=N[:1],append=N[-1:]),axis=1)*100; dy=A[:,1]-Q[:,1]; R[s]=dict(b3=b3,b2=b2,seen=seen,v=v,vk=vk,dy=dy,Q=Q,N=N,A=A)
if __name__=='__main__':
    for s in 'RL':
        r=R[s]; ex=r['b3']-r['b2']; i=[f for f in range(62,361) if ex[f]>25]
        print(s,'folded in depth by more than 25 deg:',len(i),'frames'); print('  ',' '.join(f'{f}:{r["b3"][f]:.0f}/{r["b2"][f]:.0f}{"" if r["seen"][f] else "*"}' for f in i))
        d=np.abs(np.diff(r['b3'],prepend=r['b3'][0])); print('   knee bend jumps >35 deg in a frame:',[(f,int(d[f])) for f in range(63,361) if d[f]>35])
        print('   ankle speed change >25 cm:',[(f,int(r['v'][f])) for f in range(63,360) if r['v'][f]>25])

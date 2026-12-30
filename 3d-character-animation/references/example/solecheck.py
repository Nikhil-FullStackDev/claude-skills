"""Lowest point of each sole above the floor, cm, and which bones move it. python anim/solecheck.py"""
import numpy as np
z=np.load(__import__('os').environ.get('RIGNPZ','anim/work/rig.npz')); ms=np.load('anim/work/mesh.npz'); G=z['G']; B=[str(b) for b in z['bones']]; fr=z['fr']
o={}
for k in('Sole_L','Sole_R'):
    P=ms[k].astype(float); W=z['W_'+k]; H=np.c_[P,np.ones(len(P))]; print(k,'x mean %.2f'%P[:,0].mean(),'bones',[B[i] for i in np.argsort(-W.sum(0))[:2]]); u=np.nonzero(W.sum(0)>1e-3)[0]
    o[k]=np.stack([sum(W[:,i]*(H@G[f,i,2,:]) for i in u) for f in range(len(G))]).min(1)*100; rest=P[:,2].min()*100
lo=np.minimum(o['Sole_L'],o['Sole_R']); print('rest lowest %.1f cm'%rest); air=lambda f:238<=f<=249 or 258<=f<=270
print('frame: Sole_L Sole_R'); print('  '.join('%d: %.0f %.0f'%(f,o['Sole_L'][f],o['Sole_R'][f]) for f in list(range(62,185,12))+list(range(185,238,3))+list(range(250,258))+list(range(271,361,9))))
s=np.array([lo[f] for f in range(62,361) if not air(f)]); print('standing frames, lowest sole cm: median %.1f min %.1f max %.1f, off by more than 3 cm: %d of %d'%(np.median(s),s.min(),s.max(),(abs(s-rest)>3).sum(),len(s)))

"""Single-frame pops: a joint that turns one way and at once back, or stops dead. Change of turning speed (deg/frame^2) against the speed around it. python anim/pops.py [npz] [n]"""
import sys,numpy as np; from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); N=int(sys.argv[2]) if len(sys.argv)>2 else 25; B=[str(b) for b in z['bones']]; G=z['G'].astype(float)[:,:,:3,:3]
PA=dict(chest='pelvis',head='chest',uparmR='chest',uparmL='chest',forearmR='uparmR',forearmL='uparmL',handR='forearmR',handL='forearmL',thighR='pelvis',thighL='pelvis',shinR='thighR',shinL='thighL',footR='shinR',footL='shinL',pelvis=None); o=[]; tot={}
for b,p in PA.items():
    if b not in B: continue
    R=G[:,B.index(b)]; R=np.einsum('nji,njk->nik',G[:,B.index(p)],R) if p else R; w=np.degrees(Ro.from_matrix(np.einsum('nji,njk->nik',R[:-1],R[1:])).as_rotvec()); rev=-(w[1:]*w[:-1]).sum(1)/np.maximum(np.linalg.norm(w[1:],axis=1)*np.linalg.norm(w[:-1],axis=1),1e-6); m=np.minimum(np.linalg.norm(w[1:],axis=1),np.linalg.norm(w[:-1],axis=1))*np.clip(rev,0,1); tot[b]=round(float(np.percentile(np.linalg.norm(np.diff(w,axis=0),axis=1)[62:],95)),1)
    o+=[(round(float(m[i]),1),b,i+1) for i in range(62,len(m))]
o.sort(reverse=True); print('there and back in one frame, deg:',' '.join(f'{f}:{b} {d}' for d,b,f in o[:N])); print('frames with more than 12 deg:',sum(d>12 for d,_,_ in o)); print('95% change of turning speed deg/frame2:',tot)

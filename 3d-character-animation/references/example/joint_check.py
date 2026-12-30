"""Twist of each limb bone about its own length RELATIVE to its parent, in degrees: a limb that winds up on itself shows as a large range. Swing-twist decomposition."""
import numpy as np,sys; from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=list(z['bones']); G=z['G'].astype(float); H=z['heads']
ch={'thigh':('pelvis','shin'),'shin':('thigh','foot'),'uparm':('chest','forearm'),'forearm':('uparm','hand')}
for b,(p,c) in ch.items():
    for s in 'RL':
        i=B.index(b+s); j=B.index(p if p in('pelvis','chest') else p+s); ax=H[B.index(c+s)]-H[i]; ax/=np.linalg.norm(ax); R=np.einsum('tji,tjk->tik',G[:,j,:3,:3],G[:,i,:3,:3]); q=Ro.from_matrix(R).as_quat(); tw=np.degrees(2*np.arctan2(q[:,:3]@ax,q[:,3])); tw=(tw+180)%360-180
        st=np.abs((np.diff(tw)+180)%360-180); print(f'{b+s:9s} range {tw.min():5.0f}..{tw.max():4.0f}  first 7.5 s {tw[:180].min():5.0f}..{tw[:180].max():4.0f}  biggest step {st.max():4.0f} at {st.argmax()+1}, first 7.5 s {st[:180].max():3.0f} at {st[:180].argmax()+1}; steps>40: {[int(k)+1 for k in np.nonzero(st>40)[0]]}')

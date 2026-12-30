"""Do the legs cross? Feet line and knee line against the pelvis, seen from above: 0 = right foot on the right side, 90 = one behind the other, >90 = crossed. python anim/legcross.py "FRAMES" [rig.npz]"""
import sys,numpy as np
z=np.load(sys.argv[2] if len(sys.argv)>2 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']
at=lambda b,f:G[f,B.index(b)]@np.r_[H[B.index(b)],1]
r0=H[B.index('thighR')]-H[B.index('thighL')]; r0=r0/np.linalg.norm(r0); yaw=lambda v:np.degrees(np.arctan2(v[1],v[0]))
print('frame  hip-yaw  knees-vs-hips  feet-vs-hips  side gap knees/feet cm   heights R/L ankle')
for f in eval(sys.argv[1]):
    P=G[f,B.index('pelvis')][:3,:3]@r0; h=yaw(P); k=at('shinR',f)[:3]-at('shinL',f)[:3]; a=at('footR',f)[:3]-at('footL',f)[:3]; w=lambda x:(x-h+180)%360-180
    print(f,'%7.0f %7.0f %7.0f   %6.1f %6.1f   %5.2f %5.2f'%(h,w(yaw(k)),w(yaw(a)),100*k@P,100*a@P,at('footR',f)[2],at('footL',f)[2]))

"""Trembling and sliding of the legs in the quiet parts. python anim/shake.py [npz ...]"""
import sys,numpy as np; sys.path.insert(0,'anim'); from rest import R as RR; r=dict(RR)
for P in sys.argv[1:] or ['anim/work/rig.npz']:
    z=np.load(P); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); at=lambda b,p:(np.einsum('fij,j->fi',G[:,B.index(b),:3,:3],p)+G[:,B.index(b),:3,3])*1000
    print(P)
    for a,b in((62,143),(303,360)):
        o=[]
        for n,bo,k in(('hip','pelvis','P'),('kneeR','shinR','KR'),('ankleR','footR','AR'),('toeR','footR','TR'),('kneeL','shinL','KL'),('ankleL','footL','AL'),('toeL','footL','TL')):
            v=np.diff(at(bo,r[k])[a:b+1],axis=0); j=np.linalg.norm(np.diff(v,axis=0),axis=1); rv=int(sum(np.sum((v[1:,c]*v[:-1,c]<0)&(np.abs(v[1:,c])>.4)&(np.abs(v[:-1,c])>.4)) for c in range(3))); o.append(f'{n}: jolt max {j.max():.1f} mm (frame {a+1+int(j.argmax())}), back-and-forth {rv}')
        print(' ',a,b,' | '.join(o))

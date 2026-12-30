"""Movement check: per bone, turn per frame, twist about its own length, jerk; and how far each fist reaches from its shoulder (1 = arm straight) and towards where the chest faces."""
import numpy as np; from scipy.spatial.transform import Rotation as Ro
z=np.load('anim/work/rig.npz'); B=list(z['bones']); G=z['G'].astype(float); H=z['heads']; par=list(z['par'])
def seg(b,c): u=H[B.index(c)]-H[B.index(b)]; return u/np.linalg.norm(u)
ch={'thigh':'shin','shin':'foot','uparm':'forearm','forearm':'hand'}
for s in 'RL':
    for b,c in ch.items():
        b,c=b+s,c+s; i=B.index(b); R=G[:,i,:3,:3]; ax=seg(b,c); d=R@ax; tw=[];an=[]
        for t in range(1,len(R)):
            q=Ro.from_matrix(R[t]@R[t-1].T).as_rotvec(); an.append(np.degrees(np.linalg.norm(q)))
            a,b_=d[t-1],d[t]; v=np.cross(a,b_); w=1+a@b_; K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); S=np.eye(3)+K+K@K/max(w,1e-6)
            r=Ro.from_matrix(R[t]@R[t-1].T@S.T).as_rotvec(); tw.append(np.degrees(r@b_))
        tw=np.array(tw); bad=np.nonzero(abs(tw)>35)[0]+1
        print(f'{b:9s} biggest twist/frame {abs(tw).max():5.0f} at {abs(tw).argmax()+1}; frames >35deg:',[(int(f),int(tw[f-1])) for f in bad][:16],'| net twist %.0f'%tw.sum())
def P(b): i=B.index(b); return np.einsum('tij,j->ti',G[:,i,:3,:3],H[i])+G[:,i,:3,3]
for s in 'RL':
    S,F,E=P('uparm'+s),P('hand'+s),P('forearm'+s); L=np.linalg.norm(E-S,axis=1)+np.linalg.norm(F-E,axis=1); f=-G[:,B.index('chest'),:3,1]
    r=np.linalg.norm(F-S,axis=1)/L; print(s,'reach  ',{t:round(float(r[t]),2) for t in range(143,172)}); print(s,'forward',{t:round(float(((F-S)[t]@f[t])/L[t]),2) for t in range(143,172)}); print(s,'late   ',{t:round(float(r[t]),2) for t in range(284,304)})
for b in('handR','handL','footR','footL','pelvis','head'):
    p=P(b); a=np.linalg.norm(p[2:]-2*p[1:-1]+p[:-2],axis=1)*100; print(b,'jerkiness cm: calm 80-142 median %.2f max %.1f | action median %.1f max %.1f at %d'%(np.median(a[79:141]),a[79:141].max(),np.median(a[143:309]),a[143:309].max(),143+a[143:309].argmax()+1))

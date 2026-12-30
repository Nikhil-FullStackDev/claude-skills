"""Where a thigh wobble comes from: pelvis turn, direction of the knee against the foot (swivel), roll of thigh and shin against the knee hinge, bend. python anim/legparts.py "FRAMES" [npz]"""
import sys,numpy as np
u=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def parts(p,s):
    z=np.load(p); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads'].astype(float); I=B.index; P=lambda b:np.einsum('fij,j->fi',G[:,I(b),:3,:3],H[I(b)])+G[:,I(b),:3,3]; R=lambda b:G[:,I(b),:3,:3]
    yw=lambda b:np.degrees(np.unwrap(np.arctan2((v:=R(b)@np.array([0,-1.,0]))[:,0],-v[:,1]))); Q,K,A=P('thigh'+s),P('shin'+s),P('foot'+s); e=u(A-Q); d=K-Q; d=u(d-(d*e).sum(1,keepdims=True)*e)
    r=u(R('foot'+s)@np.array([0,-1.,0])); r=u(r-(r*e).sum(1,keepdims=True)*e); sw=np.degrees(np.arctan2((np.cross(r,d)*e).sum(1),(r*d).sum(1)))
    a,b=u(K-Q),u(A-K); hn=np.cross(a,b); bend=np.degrees(np.arcsin(np.clip(np.linalg.norm(hn,axis=1),0,1))); hn=u(hn)
    def rho(bn,ax): x=R(bn)@np.array([1.,0,0]); x=u(x-(x*ax).sum(1,keepdims=True)*ax); return np.degrees(np.arctan2((np.cross(hn,x)*ax).sum(1),(hn*x).sum(1)))
    return dict(pelvis=yw('pelvis'),foot=yw('foot'+s),swivel=sw,thighroll=rho('thigh'+s,a),shinroll=rho('shin'+s,b),bend=bend)
if __name__=='__main__':
    for s in 'LR':
        o=parts(sys.argv[2] if len(sys.argv)>2 else 'anim/work/rig.npz',s); print(s,*o); [print(f,*[round(float(o[k][f]),1) for k in o]) for f in eval(sys.argv[1])]

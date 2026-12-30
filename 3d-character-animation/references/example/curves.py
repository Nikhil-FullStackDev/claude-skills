"""Curves of thighs, knees, head and pelvis over the clip, to see trembling. python anim/curves.py out.png [rig.npz] [old.npz drawn grey]"""
import sys,numpy as np,cv2
from scipy.spatial.transform import Rotation as Ro
u=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def curves(p):
    z=np.load(p); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads'].astype(float); I=B.index; P=lambda b:np.einsum('fij,j->fi',G[:,I(b),:3,:3],H[I(b)])+G[:,I(b),:3,3]; o={}
    for s in 'LR':
        k=P('shin'+s); d=u(k-P('thigh'+s)); e=u(P('foot'+s)-k); o['knee %s cm: x red, depth green, height blue'%s]=(k-k[62])*100
        o['thigh %s deg: to the side red, forward green'%s]=np.degrees(np.stack([np.arctan2(d[:,0],-d[:,2]),np.arctan2(-d[:,1],-d[:,2])],1)); T=G[:,I('thigh'+s),:3,:3]; R=np.einsum('fji,fjk->fik',G[:,I('pelvis'),:3,:3],T); a=u(H[I('shin'+s)]-H[I('thigh'+s)]); q=Ro.from_matrix(R).as_quat(); tw=2*np.degrees(np.arctan2(q[:,:3]@a,q[:,3])); 
        o['thigh %s twist red, knee bend green'%s]=np.stack([(tw+180)%360-180,np.degrees(np.arccos(np.clip((d*e).sum(1),-1,1)))],1)
    C=G[:,I('chest'),:3,:3]; hl=np.einsum('fji,fj->fi',C,P('head')-G[:,I('chest'),:3,3])*100; o['head joint on chest cm']=hl-np.median(hl[62:143],0); v=P('pelvis'); o['pelvis cm']=(v-v[62])*100; return o
if __name__=='__main__':
    A=curves(sys.argv[2] if len(sys.argv)>2 else 'anim/work/rig.npz'); Q=curves(sys.argv[3]) if len(sys.argv)>3 else None; W,H=1000,250; T=[]; K=list(A); A={k:A[k] for k in [K[0],K[3],K[1],K[4],K[2],K[5],K[6],K[7]]}
    for k,v in A.items():
        im=np.full((H,W,3),255,np.uint8); s=v[62:]; lo,hi=np.percentile(s,1)-4,np.percentile(s,99)+4; X=lambda f:int((f-60)/301*W); Y=lambda y:int(np.clip(H-(y-lo)/(hi-lo)*H,-9,H+9))
        for f in range(60,361,10): cv2.line(im,(X(f),0),(X(f),H),(215,215,215) if f%50 else (120,120,120),1); cv2.putText(im,str(f),(X(f),H-3),0,.35,(0,0,0),1)
        for vv,C in(((Q[k],[(190,190,190)]*3),) if Q else ())+((v,[(0,0,230),(0,150,0),(230,60,0)]),):
            for c in range(vv.shape[1]): cv2.polylines(im,[np.array([(X(f),Y(vv[f,c])) for f in range(62,361)])],False,C[c],1,cv2.LINE_AA)
        cv2.putText(im,f'{k}  [{lo:.0f}..{hi:.0f}]',(5,14),0,.45,(0,0,0),1); T.append(im)
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[i:i+2]) for i in range(0,len(T),2)]))

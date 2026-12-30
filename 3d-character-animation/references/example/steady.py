"""What the eye reads as shaking, every frame. python anim/steady.py [rig.npz]
thigh/shin: direction against the pelvis, size of back-and-forth steps (deg) in calm and fast parts; head joint and head turn against the chest: how far it wanders (cm, deg) and its back-and-forth; collar rim against the chest."""
import sys,numpy as np
from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads'].astype(float); I=B.index; n=len(G)
P=lambda b,p=None:np.einsum('fij,j->fi',G[:,I(b),:3,:3],H[I(b)] if p is None else p)+G[:,I(b),:3,3]; u=lambda v:v/np.linalg.norm(v,axis=-1,keepdims=True)
PH=[('calm start',62,143),('punches',143,184),('kicks',184,281),('punches 2',281,313),('last stance',313,360)]
def bf(v):      # part of each step that is taken back in the next one or two
    d=np.diff(v,axis=0); r=np.zeros(len(v)); 
    for k in(1,2):
        a,b=d[:-k],d[k:]; la,lb=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1); c=-(a*b).sum(1)/np.maximum(la*lb,1e-9); q=np.minimum(la,lb)*np.clip(c,0,1); r[1:1+len(q)]=np.maximum(r[1:1+len(q)],q)
    return r
def show(nm,v,un):
    r=bf(v); s=np.r_[0,np.linalg.norm(np.diff(v,axis=0),axis=1)]
    print('%-22s'%nm,' | '.join('%s: shake sum %.1f max %.2f@%d path %.0f net %.0f'%(p,r[a:b].sum(),r[a:b].max(),a+r[a:b].argmax(),s[a+1:b].sum(),np.linalg.norm(v[b-1]-v[a])) for p,a,b in PH),un)
for s in 'LR':
    k=P('shin'+s)-P('thigh'+s); show('knee '+s+' world',P('shin'+s)*100,'cm'); T=G[:,I('thigh'+s),:3,:3]; show('thigh '+s+' turn',np.degrees(np.unwrap(Ro.from_matrix(T@T[62].T).as_rotvec(),axis=0)) if 0 else np.degrees(np.cumsum(np.vstack([np.zeros(3),Ro.from_matrix(T[1:]@T[:-1].transpose(0,2,1)).as_rotvec()]),0)),'deg'); show('foot '+s,P('foot'+s)*100,'cm')
show('pelvis',P('pelvis')*100,'cm'); show('chest',P('chest')*100,'cm')
C=G[:,I('chest'),:3,:3]; o=G[:,I('chest'),:3,3]; hl=np.einsum('fji,fj->fi',C,P('head')-o)*100; hl-=np.median(hl[62:143],0); show('head on chest',hl,'cm'); print('   head joint against chest, range x,y,z cm per phase:',[(p,np.ptp(hl[a:b],axis=0).round(1).tolist()) for p,a,b in PH])
g=np.linalg.norm(P('head')-P('neck'),axis=1)*100; print('   neck length head to neck joint cm per phase min/max:',[(p,round(g[a:b].min(),1),round(g[a:b].max(),1)) for p,a,b in PH],'rest %.1f'%(np.linalg.norm(H[I('head')]-H[I('neck')])*100))
rh=np.einsum('fji,fjk->fik',C,G[:,I('head'),:3,:3]); w=np.degrees(np.cumsum(np.vstack([np.zeros(3),Ro.from_matrix(rh[1:]@rh[:-1].transpose(0,2,1)).as_rotvec()]),0)); show('head turn on chest',w,'deg'); show('head world',P('head')*100,'cm')
if 'col_P' in z.files: print('collar',z['col_P'].shape)

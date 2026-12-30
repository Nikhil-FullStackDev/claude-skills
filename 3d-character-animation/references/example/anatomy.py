"""Hip limits used while solving, not only while checking. Everything in the pelvis' own frame (x = his left, -y = front, z up)."""
import numpy as np
nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def front(d,t0):
    """where the knee cap looks when the thigh points along d without any turn about its length"""
    f0=np.array([0,-1.,0]); f0=nz(f0-(f0@t0)*t0); ax=np.cross(np.broadcast_to(t0,d.shape),d); w=1+d@t0; return f0+np.cross(ax,f0)+np.cross(ax,np.cross(ax,f0))/np.maximum(w,.05)[...,None]
def turn(d,cap,t0,s):
    """turn of the thigh, deg, + = knee outwards; d thigh direction, cap knee cap direction (pelvis frame)"""
    p=front(d,t0); c=cap-(cap*d).sum(-1,keepdims=True)*d; return (1 if s=='L' else -1)*np.degrees(np.arctan2((np.cross(p,c)*d).sum(-1),(p*c).sum(-1)))
def reach(d,s):
    """how high the thigh is lifted (deg from hanging) and how high it may go there: 130 in front, 105 to the side, 30 behind, 40 across"""
    el=np.degrees(np.arccos(np.clip(-d[...,2],-1,1))); az=np.degrees(np.arctan2((1 if s=='L' else -1)*d[...,0],-d[...,1])); return el,np.interp(az,[-180,-90,-35,0,90,140,180],[30,45,110,130,105,45,30])

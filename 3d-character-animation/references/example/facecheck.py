import sys,numpy as np; sys.path.insert(0,'anim'); from facemarks import EMB,BUC
from scipy.spatial.transform import Rotation as Ro
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); fo,g=z['f'],z['g']
def px(w,f): d=3.5+w[...,1]; return np.stack([384+fo[f]*w[...,0]/d,g[f]-fo[f]*.55/3.5+fo[f]*(.55-w[...,2])/d],-1)
def solve(bn,M,ax0,yy):
    # calibrate x,z of the landmark on frame 70
    b=B.index(bn); m=G[70,b]; best=None; t=np.array(M[70],float)
    for x in np.linspace(-.02,.16,91):
        for h in np.linspace(1.1,1.5,201):
            e=np.linalg.norm(px(m[:3,:3]@np.array([x,yy,h])+m[:3,3],70)-t)
            if best is None or e<best[0]: best=(e,x,h)
    p=np.array([best[1],yy,best[2]]); o={}
    for f in M:
        m=G[f,b]; a0=m[:3,:3]@np.array([0,0,p[2]])+m[:3,3]; v=m[:3,:3]@np.array([p[0],p[1],0]); ax=m[:3,2]; T=np.radians(np.arange(-70,71)); P=px(a0+np.stack([Ro.from_rotvec(ax*q).apply(v) for q in T]),f); vis=np.stack([Ro.from_rotvec(ax*q).apply(-m[:3,1]) for q in T])[:,1]
        c=np.abs(P[:,0]-M[f][0])+.12*np.abs(np.degrees(T)); k=c.argmin(); o[f]=(int(round(np.degrees(T[k]))),round(float(P[70,0]-M[f][0])),round(float(P[k,0]-M[f][0]))); 
    return p,o
if __name__=='__main__':
    yw=lambda b,f:np.degrees(np.arctan2(G[f,B.index(b),1,0],G[f,B.index(b),0,0]))
    for n,M,yy,b in(('EMBLEM',EMB,-.095,'chest'),('BUCKLE',BUC,-.09,'pelvis')):
        p,o=solve(b,M,None,yy); print(n,p.round(3)); print(' frame: yaw now, turn needed, px off now/after'); print('  '.join(f'{f}: {yw(b,f):.0f} {v[0]:+d} ({v[1]}/{v[2]})' for f,v in o.items()))

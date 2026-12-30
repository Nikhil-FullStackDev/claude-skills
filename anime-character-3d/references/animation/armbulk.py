"""Blender: give his left arm (mesh Arm_R, right in the picture) the girth of the right one. Cross-sections are widened round the arm's own axis, mostly outwards, faded at wrist and armpit; gold trims move with the skin below them.
blender -b character.blend --python anim/armbulk.py -- out.blend"""
import bpy,sys,numpy as np
from mathutils.kdtree import KDTree
def get(o): P=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',P); return P.reshape(-1,3).astype(float)
def put(o,P): o.data.vertices.foreach_set('co',P.astype(np.float32).ravel()); o.data.update()
O=bpy.data.objects; A,B=O['Arm_L'],O['Arm_R']; a,b=get(A),get(B); zs=np.arange(1.0,1.53,.01)
def prof(v):
    r=[]; c=[]
    for z in zs: q=v[abs(v[:,2]-z)<.012][:,:2]; m=(q.max(0)+q.min(0))/2; c.append(m); r.append(np.linalg.norm(q-m,axis=1).mean())
    k=np.ones(5)/5; s=lambda x:np.convolve(np.pad(x,2,'edge'),k,'valid'); return s(np.array(r)),np.stack([s(np.array(c)[:,i]) for i in(0,1)],1)
ra,ca=prof(a); rb,cb=prof(b); k=np.clip(ra/rb,1,1.6)*.985; k=1+(k-1)*np.interp(zs,[1.0,1.06,1.44,1.52],[0,1,1,.35]); print('ARM widen',dict(zip(zs[::5].round(2),k[::5].round(2))))
def field(P):
    kz=np.interp(P[:,2],zs,k); c=np.stack([np.interp(P[:,2],zs,cb[:,i]) for i in(0,1)],1); r=np.interp(P[:,2],zs,rb); N=P.copy(); N[:,:2]=c+(P[:,:2]-c)*kz[:,None]; N[:,0]+=.55*r*(kz-1); return N-P      # shifted outwards so the armpit stays free
put(B,b+field(b))
g=O['Gold']; v=get(g); t=KDTree(len(b)); [t.insert(p,i) for i,p in enumerate(b)]; t.balance()
par=list(range(len(v)))
def root(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
for e in g.data.edges: par[root(e.vertices[0])]=root(e.vertices[1])
gr={}; [gr.setdefault(root(i),[]).append(i) for i in range(len(v))]; D=field(v); n=0
for ix in gr.values():
    q=v[ix]
    if q[:,0].min()<.1 or q[:,2].min()<.98 or len(ix)<500: continue      # small buckles belong to the sash
    d=np.median([t.find(p)[2] for p in q[::max(len(q)//60,1)]])
    if d<.014: v[ix]+=D[ix]; n+=1; print('GOLD part moved',len(ix),'z %.2f-%.2f'%(q[:,2].min(),q[:,2].max()))
put(g,v); a2,_=prof(get(B)); print('ARM mean radius cm right / left before / after',[(round(z,2),round(100*x,1),round(100*y,1),round(100*w,1)) for z,x,y,w in zip(zs[::7],ra[::7],rb[::7],a2[::7])])
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index('--')+1],compress=True)

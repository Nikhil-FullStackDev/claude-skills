"""Distorted skin: in every frame, edges of body parts stretched or squashed against the rest pose. blender -b anim.blend --python stretch.py [-- step]"""
import bpy,sys,numpy as np
a=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; st=int(a[0]) if a else 1; O=[]; sc=bpy.context.scene
for o in bpy.data.objects:
    if o.type!='MESH' or o.hide_render or o.name.startswith(('Coat','Ribbon','Floor','Ground')): continue
    me=o.data; n=len(me.vertices); c=np.empty(n*3); me.vertices.foreach_get('co',c); c=c.reshape(-1,3); e=np.empty(len(me.edges)*2,int); me.edges.foreach_get('vertices',e); e=e.reshape(-1,2); L=np.linalg.norm(c[e[:,0]]-c[e[:,1]],axis=1); k=L>np.percentile(L,20); O.append((o.name,n,e[k],L[k]))
R={}
for f in range(62,361,st):
    sc.frame_set(f); dg=bpy.context.evaluated_depsgraph_get()
    for nm,n,e,L in O:
        m=bpy.data.objects[nm].evaluated_get(dg).data
        if len(m.vertices)<n: continue
        c=np.empty(len(m.vertices)*3); m.vertices.foreach_get('co',c); c=c.reshape(-1,3)[:n]; r=np.linalg.norm(c[e[:,0]]-c[e[:,1]],axis=1)/L; R.setdefault(nm,[]).append((f,np.percentile(r,99.5),(r>2.2).mean()*100,(r<.3).mean()*100))
for nm,v in R.items():
    v=np.array(v); w=v[np.argsort(-v[:,2])[:5]]; print('STR %-14s stretched>2.2x: '%nm,' '.join('%d:%.1f%%(x%.1f)'%(q[0],q[2],q[1]) for q in w),'| squashed',' '.join('%d:%.1f%%'%(q[0],q[3]) for q in v[np.argsort(-v[:,3])[:3]]))

import bpy,numpy as np
d={}
for o in bpy.data.objects:
    if o.type=='MESH':
        P=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',P); d[o.name]=P.reshape(-1,3); E=np.empty(len(o.data.edges)*2,np.int32); o.data.edges.foreach_get('vertices',E); d['E_'+o.name]=E.reshape(-1,2)
np.savez('anim/work/mesh.npz',**d)

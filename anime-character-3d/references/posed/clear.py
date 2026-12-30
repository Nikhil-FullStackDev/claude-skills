# blender -b X.blend --python clear.py : how far each hand and forearm is from the clothes (px); 0 crossings wanted
import bpy; from mathutils.bvhtree import BVHTree; S=1.85/1515; D=bpy.data.objects
T={}
for o in D:
    if o.type=='MESH' and o.name.split('_')[0] in('Hand','CoatFront','CoatBack','CoatRight','Ribbon','Pants'):
        o.modifiers.clear() if 'Outline' in o.modifiers else None; T[o.name]=BVHTree.FromPolygons([v.co for v in o.data.vertices],[p.vertices for p in o.data.polygons])
for h in('Hand_L','Hand_R'):
    for n,t in T.items():
        if n[:4]!='Hand': print('CLEAR',h,n,'crossings',len(T[h].overlap(t)),'gap px %.1f'%(min(t.find_nearest(v.co)[3] for v in D[h].data.vertices)/S))

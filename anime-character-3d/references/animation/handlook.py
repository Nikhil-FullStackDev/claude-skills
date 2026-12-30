"""blender -b --python anim/handlook.py -- hands.npz outdir : every pose from the back, the palm, the thumb side and the front, with ink line, as one picture per view"""
import bpy,sys,os,numpy as np; from mathutils import Vector; a=sys.argv[sys.argv.index('--')+1:]; sys.path.insert(0,'anim'); import handpose as H
z=np.load(a[0]); V,F,W=z['V'].astype(float),z['F'],z['W']; sc=bpy.context.scene; [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]
def mat(c,cull=False):
    m=bpy.data.materials.new('m'); m.use_nodes=True; m.use_backface_culling=cull; N=m.node_tree.nodes; N.clear(); e=N.new('ShaderNodeEmission'); o=N.new('ShaderNodeOutputMaterial'); m.node_tree.links.new(e.outputs[0],o.inputs[0]); e.inputs[0].default_value=(.004,.003,.005,1)
    if c: t=N.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(os.path.abspath(c)); m.node_tree.links.new(t.outputs[0],e.inputs[0])
    return m
ms=[mat('anim/hand.png'),mat(None,True)]; names=a[2].split(',') if len(a)>2 else list(H.POSE)
for i,p in enumerate(names):
    T=H.fk(H.P_(p) if p in H.POSE else eval(p)); X=np.einsum('ni,nj->nij',W[:,-1:],np.eye(4)[:1])[:,0]*0; Vh=np.c_[V,np.ones(len(V))]; X=W[:,-1:]*Vh
    for k,b in enumerate(H.BN): X=X+W[:,k:k+1]*(Vh@T[b][0].T)
    me=bpy.data.meshes.new(p[:9]); me.from_pydata((X[:,:3]).tolist(),[],[tuple(dict.fromkeys(f)) for f in F.tolist()]); [me.materials.append(m) for m in ms]; me.uv_layers.new(name='UV').data.foreach_set('uv',z['UV'].ravel()); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool)); o=bpy.data.objects.new(p[:9],me); sc.collection.objects.link(o); o.location=(0,i*.24,0); s=o.modifiers.new('o','SOLIDIFY'); s.thickness=.0011; s.offset=1; s.use_flip_normals=True; s.use_rim=False; s.material_offset=1
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.45,.5,.55,1); sc.render.engine='BLENDER_EEVEE'; sc.view_settings.view_transform='Standard'
n=len(names); cd=bpy.data.cameras.new('c'); c=bpy.data.objects.new('c',cd); sc.collection.objects.link(c); sc.camera=c; cd.type='ORTHO'; cd.ortho_scale=.24*n; sc.render.resolution_x=320*n; sc.render.resolution_y=320; os.makedirs(a[1],exist_ok=True); mid=Vector((.08,.12*(n-1),0))
for nm,d,up in(('back',(0,0,-1),(1,0,0)),('palm',(0,0,1),(1,0,0)),('front',(1,0,-.15),(0,0,-1))):
    d=Vector(d).normalized(); c.location=mid+d; zz=d; xx=Vector(up).cross(zz).normalized(); yy=zz.cross(xx); from mathutils import Matrix; c.rotation_euler=Matrix((xx,yy,zz)).transposed().to_euler(); sc.render.filepath=os.path.abspath(f'{a[1]}/{nm}.png'); bpy.ops.render.render(write_still=True)
# from the thumb side each hand alone
cd.ortho_scale=.24; sc.render.resolution_x=320
for i,p in enumerate(names):
    for o in bpy.data.objects:
        if o.type=='MESH': o.hide_render=o.name!=p[:9]
    d=Vector((0,1,0)); c.location=Vector((.08,i*.24,0))+d; from mathutils import Matrix; zz=d; yy=Vector((1,0,0)); xx=yy.cross(zz); c.rotation_euler=Matrix((xx,yy,zz)).transposed().to_euler(); sc.render.filepath=os.path.abspath(f'{a[1]}/side{i}.png'); bpy.ops.render.render(write_still=True)

"""The finished fight from any side, camera following the hips. blender -b anim.blend --python orbit.py -- "[(frame,azimuth),...]" outdir [size px] [height m shown] [bone] [elevation deg]
azimuth 0 = as the clip, 90 = from his left (picture right), -90 = from his right, 180 = behind."""
import bpy,sys,os,math; from mathutils import Vector
a=sys.argv[sys.argv.index('--')+1:]; L=eval(a[0]); o=a[1]; S=int(a[2]) if len(a)>2 else 360; W=float(a[3]) if len(a)>3 else 2.1; bn=a[4] if len(a)>4 else 'pelvis'; el=math.radians(float(a[5]) if len(a)>5 else 0)
sc=bpy.context.scene; sc.render.engine='BLENDER_EEVEE'; cd=bpy.data.cameras.new('Orb'); c=bpy.data.objects.new('Orb',cd); sc.collection.objects.link(c); cd.type='ORTHO'; cd.ortho_scale=W; sc.camera=c; sc.render.resolution_x=sc.render.resolution_y=S; sc.render.film_transparent=False
try: sc.eevee.taa_render_samples=4
except Exception: pass
w=sc.world or bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.45,.5,.55,1)
A=[q for q in bpy.data.objects if q.type=='ARMATURE'][0]; os.makedirs(o,exist_ok=True); CC=bpy.data.objects.get('ClipCam')
NPZ=os.environ.get('BODYNPZ')          # another solve without its cloth, on the same model: quick look at body, hands and feet
if NPZ:
    import numpy as np; from mathutils import Matrix
    z=np.load(NPZ); B=[str(b) for b in z['bones']]; GG=z['G'].astype(float).copy(); GG[:,:,:2,3]+=z['walk'][:,None]; A.animation_data.action=None; bb=[b for b in A.data.bones if b.name in B]; RM={b.name:np.array(b.matrix_local) for b in A.data.bones}
    for q in bpy.data.objects:
        if q.name.split('_')[0] in('CoatBack','CoatTail','CoatFront','CoatRight','Ribbon'): q.hide_render=True
def setpose(f):
    if not NPZ: return
    g=GG[int(f)]
    for b in bb:
        M=g[B.index(b.name)]@RM[b.name]; p=b.parent
        L=np.linalg.inv(RM[b.name])@M if p is None else np.linalg.inv(g[B.index(p.name)]@RM[p.name]@np.linalg.inv(RM[p.name])@RM[b.name])@M
        A.pose.bones[b.name].matrix_basis=Matrix(L.tolist())
    bpy.context.view_layer.update()
for f,az in L:
    sc.frame_set(f); setpose(f); sc.camera=c if az is not None else CC; sc.render.resolution_x=S if az is not None else int(S*1.5); p=A.matrix_world@A.pose.bones[bn].head; az_=az; az=az or 0; r=math.radians(az); d=Vector((math.sin(r)*math.cos(el),-math.cos(r)*math.cos(el),math.sin(el))); c.location=p+d*6; c.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); sc.render.filepath=os.path.abspath(f'{o}/{f:03d}_{az_}.png'); bpy.ops.render.render(write_still=True)
print('ORBIT',len(L))

"""The same frames from another side: blender -b anim.blend --python anim/rendside.py -- "FRAMES" degrees outdir   (90 = from his left when he faces the clip camera, -90 = from his right, 180 = behind)"""
import bpy,sys,os,math; from mathutils import Vector,Matrix; a=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; sc.render.engine='BLENDER_EEVEE'
try: sc.eevee.taa_render_samples=4
except Exception: pass
A=[o for o in sc.objects if o.type=='ARMATURE'][0]; c=bpy.data.objects.new('S',bpy.data.cameras.new('S')); sc.collection.objects.link(c); c.data.type='ORTHO'; c.data.ortho_scale=2.5; sc.camera=c; sc.render.resolution_x=sc.render.resolution_y=420; sc.render.resolution_percentage=100; g=math.radians(float(a[1])); os.makedirs(a[2],exist_ok=True)
for f in eval(a[0]):
    sc.frame_set(f); p=A.matrix_world@A.pose.bones['pelvis'].matrix.translation; d=Vector((math.sin(g),-math.cos(g),0)); c.matrix_world=Matrix.Translation(Vector(p)+d*6)@(-d).to_track_quat('-Z','Y').to_matrix().to_4x4(); sc.camera=c
    sc.render.filepath=os.path.abspath(f'{a[2]}/{f:03d}.png'); bpy.ops.render.render(write_still=True)
print('SIDE',len(eval(a[0])))

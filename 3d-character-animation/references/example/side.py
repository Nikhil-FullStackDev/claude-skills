# side view of a frame range: python anim/side.py is run by blender: -- "FRAMES" AZ outdir
import bpy,sys,math,os; a=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; sc.render.engine='BLENDER_EEVEE'
c=bpy.data.cameras.new('s'); o=bpy.data.objects.new('s',c); sc.collection.objects.link(o); c.type='ORTHO'; c.ortho_scale=2.6; az=math.radians(float(a[1]))
o.location=(6*math.sin(az),-6*math.cos(az),.95); o.rotation_euler=(math.pi/2,0,az); sc.camera=o; c.clip_end=50
if o.animation_data: o.animation_data_clear()
sc.render.resolution_x=360; sc.render.resolution_y=360; sc.render.resolution_percentage=100
for f in eval(a[0]): sc.frame_set(f); sc.camera=o; sc.render.filepath=os.path.abspath(f'{a[2]}/{f:03d}.png'); bpy.ops.render.render(write_still=True)
print('RENDERED')

"""blender -b anim.blend --python neckview.py -- "[(frame,angle),..]" outdir : head and collar large, seen from any side (deg, 0 = clip camera side)"""
import bpy,sys,math,os; from mathutils import Vector
a=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; A=bpy.data.objects['Rig']; cd=bpy.data.cameras.new('n'); c=bpy.data.objects.new('n',cd); sc.collection.objects.link(c); sc.camera=c; cd.type='ORTHO'; cd.ortho_scale=.52; sc.render.resolution_x=sc.render.resolution_y=480
for f,t in eval(a[0]):
    sc.frame_set(f); p=(A.pose.bones['head'].matrix@Vector((0,0,0))); t=math.radians(t); c.location=p+Vector((3*math.sin(t),-3*math.cos(t),.15)); c.rotation_euler=(p-c.location).to_track_quat('-Z','Y').to_euler(); sc.render.filepath=os.path.abspath(f'{a[1]}/n{f:03d}_{round(math.degrees(t))}.png'); bpy.ops.render.render(write_still=True)

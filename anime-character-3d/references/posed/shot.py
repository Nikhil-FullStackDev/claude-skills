# blender -b X.blend --python shot.py -- OUT views: name:az:cx:cz_row:heightpx
import bpy,sys,math; from mathutils import Vector
import os; PX=int(os.environ.get("PX",0)); a=sys.argv[sys.argv.index('--')+1:]; S=1.85/1515; s=bpy.context.scene; s.render.engine='BLENDER_EEVEE'; s.view_settings.view_transform='Standard'; s.render.film_transparent=True; s.render.image_settings.color_mode='RGBA'
if a[1]=='clay':
    a.pop(1); m=bpy.data.materials.new('clay'); m.use_nodes=True
    for o in bpy.data.objects:
        if o.type=='MESH': o.modifiers.clear(); o.data.materials.clear(); o.data.materials.append(m)
    for d,e in(((-1,1.2,-1.2),3),((1.2,-1,-.3),1.5)): l=bpy.data.lights.new('l','SUN'); l.energy=e; o=bpy.data.objects.new('l',l); o.rotation_euler=Vector(d).to_track_quat('-Z','Y').to_euler(); s.collection.objects.link(o)
c=bpy.data.objects.new('vc',bpy.data.cameras.new('vc')); s.collection.objects.link(c); s.camera=c; c.data.type='ORTHO'; c.data.clip_end=50
for v in a[1:]:
    n,az,cx,cz,h,asp=(v.split(':')+['.66667'])[:6]; az,cx,cz,h,asp=map(float,(az,cx,cz,h,asp)); s.render.resolution_y=PX or (1536 if h>1000 else 900); s.render.resolution_x=round(s.render.resolution_y*asp); c.data.ortho_scale=h*S*max(1,asp)
    r=math.radians(az); d=Vector((math.sin(r),-math.cos(r),0)); c.location=Vector((((cx-520)*S)*abs(math.cos(r)),0,(1518-cz)*S))+d*8; c.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler(); s.render.filepath=f'{a[0]}_{n}.png'; bpy.ops.render.render(write_still=True)

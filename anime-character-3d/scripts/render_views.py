"""blender -b model.blend --python render_views.py -- OUT_PREFIX [--az 0,-90,180] [--target 0,0,.9] [--ortho 1.95] [--res 700x1100] [--clay]
Azimuth: 0 front, -90 side with the character facing right, 180 back. PNGs have a transparent background."""
import bpy, sys, math, argparse
from mathutils import Vector
p=argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--az',default='0,-90,180'); p.add_argument('--target',default='0,0,.9')
p.add_argument('--ortho',type=float,default=1.95); p.add_argument('--res',default='700x1100'); p.add_argument('--clay',action='store_true')
argv=sys.argv[sys.argv.index('--')+1:]
for i,v in enumerate(argv):                       # argparse mistakes "-90,0" for a flag
    if v in('--az','--target') and i+1<len(argv): argv[i]=f'{v}={argv[i+1]}'; argv[i+1]=None
a=p.parse_args([v for v in argv if v is not None])
s=bpy.context.scene
try: s.render.engine='BLENDER_EEVEE'
except Exception: s.render.engine='BLENDER_EEVEE_NEXT'
s.view_settings.view_transform='Standard'          # AgX/Filmic would shift the palette
s.render.film_transparent=True; s.render.image_settings.file_format='PNG'; s.render.image_settings.color_mode='RGBA'
s.render.resolution_x,s.render.resolution_y=map(int,a.res.split('x'))
if a.clay:
    m=bpy.data.materials.new('clay'); m.use_nodes=True
    for o in bpy.data.objects:
        if o.type=='MESH': o.modifiers.clear(); o.data.materials.clear(); o.data.materials.append(m)
    for d,e in(((-1,1.2,-1.2),3),((1.2,1,-.3),1.2)):
        l=bpy.data.lights.new('l','SUN'); l.energy=e; o=bpy.data.objects.new('l',l); o.rotation_euler=Vector(d).to_track_quat('-Z','Y').to_euler(); s.collection.objects.link(o)
c=bpy.data.objects.new('viewcam',bpy.data.cameras.new('viewcam')); s.collection.objects.link(c); s.camera=c; c.data.type='ORTHO'; c.data.ortho_scale=a.ortho
t=Vector(map(float,a.target.split(',')))
for z in a.az.split(','):
    r=math.radians(float(z)); d=Vector((math.sin(r),-math.cos(r),0)); c.location=t+d*5; c.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler()
    s.render.filepath=f'{a.out}_{z}.png'; bpy.ops.render.render(write_still=True)

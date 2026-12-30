import bpy,sys; a=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; sc.render.engine='BLENDER_EEVEE'
try: sc.eevee.taa_render_samples=int(a[1])
except Exception: pass
fs=eval(a[0])
# the clip is filmed with motion blur; without it fast moves look like a row of stills
if len(a)>3: sc.render.use_motion_blur=True; sc.render.motion_blur_shutter=float(a[3]); sc.eevee.motion_blur_steps=3 if hasattr(sc.eevee,'motion_blur_steps') else 1; sc.render.motion_blur_position='CENTER'
sc.render.resolution_x,sc.render.resolution_y=1536,1024
for f in fs: sc.frame_set(f); sc.render.filepath=__import__('os').path.abspath(f'{a[2]}/{f:03d}.png'); bpy.ops.render.render(write_still=True)
print('RENDERED',len(fs))

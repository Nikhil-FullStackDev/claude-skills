import bpy,sys; a=sys.argv[sys.argv.index('--')+1:]; sc=bpy.context.scene; sc.render.engine='BLENDER_EEVEE'
try: sc.eevee.taa_render_samples=int(a[1])
except Exception: pass
fs=eval(a[0])
for f in fs: sc.frame_set(f); sc.render.filepath=__import__('os').path.abspath(f'{a[2]}/{f:03d}.png'); bpy.ops.render.render(write_still=True)
print('RENDERED',len(fs))

"""blender -b CHARACTER.blend --python restill.py -- OUT.glb SKILL_SCRIPTS : write the still .glb again from a finished, already baked .blend after a mesh repair"""
import bpy,sys,os; OUT,SK=sys.argv[-2:]; bpy.ops.object.select_all(action='DESELECT')
for o in bpy.data.objects:
    if o.type in('MESH','EMPTY'): o.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT,export_apply=True,use_selection=True,export_yup=True,export_animations=False,export_image_format='JPEG',export_image_quality=92)
sys.path.insert(0,SK); import unlit; unlit.convert(OUT); print('GLB MB',os.path.getsize(OUT)/1e6)

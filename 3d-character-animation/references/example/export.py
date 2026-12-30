"""blender -b anim.blend --python export.py -- OUT SKILL_SCRIPTS : packed .blend and animated .glb"""
import bpy,sys,os; OUT,SK=sys.argv[-2:]; D=bpy.data; sc=bpy.context.scene; sc.frame_set(62)
for a in list(D.actions):
    if a.name!='Fight' and not a.users: D.actions.remove(a)
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=OUT+'.blend',compress=True)
fm=D.materials['Face'].node_tree; fm.links.new([q for q in fm.nodes if q.type=='TEX_IMAGE' and q.image.name=='face.png'][0].outputs[0],[q for q in fm.nodes if q.type=='EMISSION'][0].inputs[0])      # one picture for the .glb
for q in list(fm.nodes):
    if q.type=='MIX' or (q.type=='TEX_IMAGE' and q.image.name!='face.png'): fm.nodes.remove(q)
fm.animation_data_clear()
bpy.ops.object.select_all(action='DESELECT')
for o in D.objects:
    if o.type in('MESH','ARMATURE'): o.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT+'.glb',export_apply=True,use_selection=True,export_yup=True,export_animations=True,export_animation_mode='ACTIVE_ACTIONS',export_force_sampling=False,export_skins=True,export_influence_nb=4,export_image_format='JPEG',export_image_quality=92,export_optimize_animation_size=True)
sys.path.insert(0,SK); import unlit; unlit.convert(OUT+'.glb'); print('GLB MB',os.path.getsize(OUT+'.glb')/1e6)

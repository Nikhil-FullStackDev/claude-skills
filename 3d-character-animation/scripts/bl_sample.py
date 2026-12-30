"""Blender: read the animation of a rig into the neutral format.
blender -b scene.blend --python bl_sample.py -- out.npz [--frames 0,120] [--map map.json] [--rig NAME] [--import file.glb|.fbx]"""
import bpy, sys, os, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--frames'); ap.add_argument('--map'); ap.add_argument('--rig'); ap.add_argument('--import', dest='imp')
a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:])
if a.imp:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(a.imp)) if a.imp.lower().endswith(('.glb', '.gltf')) else bpy.ops.import_scene.fbx(filepath=os.path.abspath(a.imp))
sc = bpy.context.scene; rigs = [o for o in bpy.data.objects if o.type == 'ARMATURE']
if not rigs: sys.exit('No armature in this file.')
rig = bpy.data.objects[a.rig] if a.rig else max(rigs, key=lambda o: len(o.data.bones))
act = rig.animation_data.action if rig.animation_data else None
f0, f1 = map(int, a.frames.split(',')) if a.frames else (map(int, act.frame_range) if act else (sc.frame_start, sc.frame_start))
bones = list(rig.data.bones); depth = lambda b: 0 if b.parent is None else 1 + depth(b.parent); bones.sort(key=depth); names = [b.name for b in bones]
M = np.array(rig.matrix_world); rest = np.array([M @ np.array(b.matrix_local) for b in bones]); inv = np.linalg.inv(rest); W = lambda v: (M @ np.r_[np.array(v), 1])[:3]
frames = list(range(f0, f1 + 1)); D = np.zeros((len(frames), len(bones), 4, 4))
for i, f in enumerate(frames):
    sc.frame_set(f); m = np.array(rig.matrix_world)
    D[i] = np.array([m @ np.array(rig.pose.bones[n].matrix) for n in names]) @ inv
# floor and height from the meshes in the rest pose
low, top = [], []
rig.data.pose_position = 'REST'; bpy.context.view_layer.update()
for o in bpy.data.objects:
    if o.type == 'MESH' and any(q.type == 'ARMATURE' and q.object == rig for q in o.modifiers) or o.type == 'MESH' and o.parent == rig:
        z = [(o.matrix_world @ v.co).z for v in o.data.vertices]
        if z: low.append(min(z)); top.append(max(z))
rig.data.pose_position = 'POSE'
par = [names.index(b.parent.name) if b.parent else -1 for b in bones]
np.savez_compressed(a.out, roles='', map=open(a.map, encoding='utf-8').read() if a.map else '{}', bones=np.array(names), parent=par, head=[W(b.head_local) for b in bones], tail=[W(b.tail_local) for b in bones], D=D, fps=sc.render.fps / sc.render.fps_base,
                    frames=frames, floor=min(low) if low else 0., height=(max(top) - min(low)) if low else 0.)
print('SAMPLED', len(frames), 'frames', len(names), 'bones from', rig.name)

"""Blender: key a motion file onto the rig it was made for.
blender -b character.blend --python bl_apply.py -- motion.npz out.blend [--glb out.glb] [--rig NAME] [--name Action]
Constraints on the rig are muted, because they would fight the keys. Matrices are set through matrix_basis, so no bone order problems."""
import bpy, sys, os, argparse
import numpy as np
from mathutils import Matrix
ap = argparse.ArgumentParser(); ap.add_argument('npz'); ap.add_argument('out'); ap.add_argument('--glb'); ap.add_argument('--rig'); ap.add_argument('--name', default='Motion')
a = ap.parse_args(sys.argv[sys.argv.index('--') + 1:]); z = np.load(a.npz); names = [str(b) for b in z['bones']]; D = z['D'].astype(float); fr = z['frames']; sc = bpy.context.scene
rigs = [o for o in bpy.data.objects if o.type == 'ARMATURE']; rig = bpy.data.objects[a.rig] if a.rig else max(rigs, key=lambda o: len(o.data.bones))
miss = [n for n in names if n not in rig.data.bones]
if miss: sys.exit(f'The rig has no bone {miss[:5]}: this motion belongs to another rig. Sample this rig first.')
n = 0
for pb in rig.pose.bones:
    pb.rotation_mode = 'QUATERNION'
    for c in pb.constraints: c.mute = True; n += 1
if n: print('muted', n, 'constraints')
if rig.animation_data: rig.animation_data_clear()
ad = rig.animation_data_create(); ad.action = bpy.data.actions.new(a.name)
Wi = np.linalg.inv(np.array(rig.matrix_world)); W = np.array(rig.matrix_world); rest = {b.name: np.array(b.matrix_local) for b in rig.data.bones}; last = {}
sc.frame_start, sc.frame_end = int(fr[0]), int(fr[-1]); sc.render.fps = int(round(float(z['fps'])))
P = np.einsum('ij,fbjk,kl->fbil', Wi, D, W)          # carried into the rig's own space
idx = {b: i for i, b in enumerate(names)}
for b in names:
    i = idx[b]; pb = rig.pose.bones[b]; par = pb.parent.name if pb.parent else None; X = P[:, i] @ rest[b]
    if par is None: B = np.linalg.inv(rest[b]) @ X
    else: B = np.linalg.inv(rest[b]) @ np.linalg.inv(P[:, idx[par]]) @ X
    moved = par is None or np.abs(B[:, :3, 3]).max() > 1e-4; q0 = None
    for k, f in enumerate(fr):
        l, q, _ = Matrix(B[k].tolist()).decompose()
        if q0 is not None and q.dot(q0) < 0: q.negate()
        q0 = q; pb.rotation_quaternion = q; pb.keyframe_insert('rotation_quaternion', frame=int(f))
        if moved: pb.location = l; pb.keyframe_insert('location', frame=int(f))
sc.frame_set(int(fr[0])); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out), compress=True)
if a.glb: bpy.ops.export_scene.gltf(filepath=os.path.abspath(a.glb), export_animations=True, export_force_sampling=True)
for x in (a.out + '1',):
    if os.path.exists(x): os.remove(x)
print('APPLIED', len(fr), 'frames to', rig.name)

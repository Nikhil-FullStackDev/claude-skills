"""Blender: chosen frames from chosen sides, small and fast, camera following the hips.
blender -b anim.blend --python bl_views.py -- OUTDIR --frames 10,12,14 [--az 0,90,180,-90] [--size 320] [--shown 1.25] [--role head] [--rig NAME] [--npz motion.npz] [--camera]
az: 0 = in front of him, 90 = from his left, -90 = from his right, 180 = behind. --shown: picture height in body heights (.4 with --role head for a close-up).
--npz shows another version of the motion on the same rig without saving a file. --camera also renders the scene's own camera (name cam)."""
import bpy, sys, os, math, argparse
import numpy as np
from mathutils import Vector, Matrix
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--frames', required=True); ap.add_argument('--az', default='0,90,180,-90'); ap.add_argument('--size', type=int, default=320); ap.add_argument('--shown', type=float, default=1.25); ap.add_argument('--role', default='pelvis'); ap.add_argument('--rig'); ap.add_argument('--npz'); ap.add_argument('--bone'); ap.add_argument('--camera', action='store_true')
raw = sys.argv[sys.argv.index('--') + 1:]; a = ap.parse_args(raw); sc = bpy.context.scene; own = sc.camera
rig = bpy.data.objects[a.rig] if a.rig else max([o for o in bpy.data.objects if o.type == 'ARMATURE'], key=lambda o: len(o.data.bones)); names = [b.name for b in rig.data.bones]
def pick(words):
    for w in words:
        for n in names:
            if n.lower().split(':')[-1].replace('def-', '') == w: return n
bone = a.bone or (pick(['head']) if a.role == 'head' else pick(['pelvis', 'hips', 'hip', 'spine'])) or names[0]
W = np.array(rig.matrix_world); rest = {b.name: np.array(b.matrix_local) for b in rig.data.bones}; z = None
if a.npz:
    z = np.load(a.npz); idx = {str(b): i for i, b in enumerate(z['bones'])}; P = np.einsum('ij,fbjk,kl->fbil', np.linalg.inv(W), z['D'].astype(float), W); at = {int(f): i for i, f in enumerate(z['frames'])}
    if rig.animation_data: rig.animation_data_clear()
    for pb in rig.pose.bones:
        for c in pb.constraints: c.mute = True
def pose(f):
    if z is None: return
    g = P[at[f]]
    for b in idx:
        p = rig.data.bones[b].parent; X = g[idx[b]] @ rest[b]; B = np.linalg.inv(rest[b]) @ (np.linalg.inv(g[idx[p.name]]) if p else np.eye(4)) @ X; rig.pose.bones[b].matrix_basis = Matrix(B.tolist())
    bpy.context.view_layer.update()
pts = [o for o in bpy.data.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' for m in o.modifiers)]; hs = [(o.matrix_world @ v.co).z for o in pts for v in list(o.data.vertices)[::7]]; H = max(hs) - min(hs) if hs else 1.8
f0 = sum((Vector(rig.data.bones[n].tail_local) - Vector(rig.data.bones[n].head_local) for n in names if n.lower().split(':')[-1].rstrip('lr._').endswith(('foot',)) or 'foot' in n.lower() and 'fore' not in n.lower()), Vector()); f0 = rig.matrix_world.to_3x3() @ f0; yaw0 = math.atan2(f0.y, f0.x) if f0.xy.length > 1e-3 else -math.pi / 2
cd = bpy.data.cameras.new('V'); cd.type = 'ORTHO'; cd.ortho_scale = a.shown * H; cd.clip_end = 1000; cam = bpy.data.objects.new('V', cd); sc.collection.objects.link(cam); sc.render.resolution_x = sc.render.resolution_y = a.size; sc.render.resolution_percentage = 100; sc.render.film_transparent = False; sc.render.image_settings.file_format = 'PNG'; sc.render.use_motion_blur = False
try: sc.render.engine = 'BLENDER_EEVEE'
except Exception: sc.render.engine = 'BLENDER_EEVEE_NEXT'
try: sc.eevee.taa_render_samples = 6
except Exception: pass
w = sc.world or bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes.get('Background')
if bg: bg.inputs[0].default_value = (.5, .54, .6, 1); bg.inputs[1].default_value = 1
if not any(o.type == 'LIGHT' for o in bpy.data.objects): L = bpy.data.objects.new('Sun', bpy.data.lights.new('Sun', 'SUN')); L.data.energy = 2.5; L.rotation_euler = (.8, .2, .5); sc.collection.objects.link(L)
bpy.ops.mesh.primitive_plane_add(size=40 * H, location=(0, 0, (min(hs) if hs else 0) - .002)); fl = bpy.context.object; m = bpy.data.materials.new('floor'); m.use_nodes = True; nt = m.node_tree; ck = nt.nodes.new('ShaderNodeTexChecker'); ck.inputs['Scale'].default_value = 80; ck.inputs['Color1'].default_value = (.42, .44, .47, 1); ck.inputs['Color2'].default_value = (.34, .36, .39, 1); nt.links.new(ck.outputs[0], nt.nodes['Principled BSDF'].inputs['Base Color']); fl.data.materials.append(m)
os.makedirs(a.out, exist_ok=True); n = 0
for f in map(int, a.frames.split(',')):
    sc.frame_set(f); pose(f); c = rig.matrix_world @ rig.pose.bones[bone].head
    for az in map(float, a.az.split(',')):
        t = yaw0 + math.radians(az); d = Vector((math.cos(t), math.sin(t), .12)).normalized(); cam.location = c + d * 6 * H; cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); sc.camera = cam; sc.render.filepath = os.path.abspath(f'{a.out}/{f:04d}_{az:g}.png'); bpy.ops.render.render(write_still=True); n += 1
    if a.camera and own: sc.camera = own; sc.render.filepath = os.path.abspath(f'{a.out}/{f:04d}_cam.png'); bpy.ops.render.render(write_still=True)
print('VIEWS', n)

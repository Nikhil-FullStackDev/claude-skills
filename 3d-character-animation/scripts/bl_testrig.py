"""Blender: a jointed dummy, 1.8 m, to try a motion on before the real character exists.  blender -b --factory-startup --python bl_testrig.py -- out.blend [mixamo|plain]"""
import bpy, sys, os, math
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]; mix = len(a) < 2 or a[1] == 'mixamo'; bpy.ops.wm.read_factory_settings(use_empty=True)
B = [('Hips', None, (0, 0, .97), (0, 0, 1.08), .13), ('Spine', 'Hips', (0, 0, 1.08), (0, 0, 1.22), .12), ('Spine2', 'Spine', (0, 0, 1.22), (0, 0, 1.47), .14), ('Neck', 'Spine2', (0, 0, 1.47), (0, -.01, 1.57), .05), ('Head', 'Neck', (0, -.01, 1.57), (0, -.01, 1.8), .1)]
for s, x in (('Left', 1), ('Right', -1)):
    P = lambda *v: (v[0] * x, v[1], v[2])
    B += [(s + 'Shoulder', 'Spine2', P(.03, 0, 1.44), P(.17, 0, 1.44), .05), (s + 'Arm', s + 'Shoulder', P(.17, 0, 1.44), P(.36, .01, 1.24), .045), (s + 'ForeArm', s + 'Arm', P(.36, .01, 1.24), P(.53, -.01, 1.05), .038), (s + 'Hand', s + 'ForeArm', P(.53, -.01, 1.05), P(.63, -.02, .93), .045),
          (s + 'UpLeg', 'Hips', P(.095, 0, .94), P(.1, -.01, .52), .075), (s + 'Leg', s + 'UpLeg', P(.1, -.01, .52), P(.1, .02, .1), .052), (s + 'Foot', s + 'Leg', P(.1, .02, .1), P(.1, -.13, .03), .042), (s + 'ToeBase', s + 'Foot', P(.1, -.13, .03), P(.1, -.2, .03), .03)]
plain = dict(Hips='pelvis', Spine='spine', Spine2='chest', Neck='neck', Head='head', Shoulder='clavicle', Arm='uparm', ForeArm='forearm', Hand='hand', UpLeg='thigh', Leg='shin', Foot='foot', ToeBase='toe')
def nm(n):
    if mix: return 'mixamorig:' + n
    for s in ('Left', 'Right'):
        if n.startswith(s): return plain[n[len(s):]] + '_' + s[0]
    return plain[n]
ar = bpy.data.armatures.new('Rig'); rig = bpy.data.objects.new('Rig', ar); bpy.context.scene.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
for n, p, h, t, r in B:
    e = ar.edit_bones.new(nm(n)); e.head = h; e.tail = t
    if p: e.parent = ar.edit_bones[nm(p)]
bpy.ops.object.mode_set(mode='OBJECT')
col = dict(L=(.85, .25, .2, 1), R=(.2, .4, .85, 1), M=(.75, .75, .72, 1), F=(.1, .1, .12, 1)); mats = {}
for k, c in col.items():
    m = bpy.data.materials.new('M' + k); m.diffuse_color = c; m.use_nodes = True; m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = c; mats[k] = m
def ball(c, r, n, m, sc=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=r, location=c); o = bpy.context.object; o.scale = sc; bpy.ops.object.transform_apply(location=True, rotation=True, scale=True); return o, n, m
parts = []
for n, p, h, t, r in B:
    h, t = Vector(h), Vector(t); k = 'L' if n.startswith('Left') else 'R' if n.startswith('Right') else 'M'
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=r * .92, depth=(t - h).length, location=(h + t) / 2, rotation=(t - h).to_track_quat('Z', 'Y').to_euler()); bpy.ops.object.transform_apply(location=True, rotation=True, scale=True); parts.append((bpy.context.object, n, k))
    parts += [ball(h, r, n, k), ball(t, r * .95, n, k)]
parts += [ball((x * .04, -.1, 1.7), .017, 'Head', 'F') for x in (1, -1)] + [ball((0, -.115, 1.66), .02, 'Head', 'M')]
for o, n, k in parts:
    o.data.materials.append(mats[k]); g = o.vertex_groups.new(name=nm(n)); g.add(range(len(o.data.vertices)), 1, 'REPLACE'); [setattr(f, 'use_smooth', True) for f in o.data.polygons]
bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o, _, _ in parts]; bpy.context.view_layer.objects.active = parts[0][0]; bpy.ops.object.join(); o = bpy.context.object; o.name = 'Dummy'; o.parent = rig; o.modifiers.new('Rig', 'ARMATURE').object = rig
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a[0]), compress=True); print('DUMMY', a[0])

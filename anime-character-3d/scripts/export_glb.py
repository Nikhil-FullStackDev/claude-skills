"""blender -b built.blend --python export_glb.py -- CONFIG.json OUT_WITHOUT_EXTENSION
CONFIG: {"faces": {"Shirt": 26000}, "bake": {"Shirt": 2048}} - keys match object names up to the first "_".
"faces" = decimation target in triangles; "image": "JPEG" makes the GLB much smaller (web upload limits); "bake" = texture size for parts whose material is procedural.
Decimates, bakes emission to textures, saves .blend + .glb and converts the GLB to unlit materials."""
import bpy, os, sys, json
CFG, OUT = sys.argv[-2:]; CFG = json.load(open(CFG)); HERE = os.path.dirname(os.path.abspath(__file__)); D = bpy.data.objects; sc = bpy.context.scene
FACES, BAKE = CFG.get('faces', {}), CFG.get('bake', {})
sc.render.engine = 'CYCLES'; sc.cycles.samples = 4; sc.cycles.device = 'CPU'
sc.render.bake.margin = 6; sc.cycles.samples = 4
def only(o):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
for o in [o for o in D if o.type == 'MESH']:
    key = o.name.split('_')[0]
    if key in FACES:
        n = sum(len(p.vertices) - 2 for p in o.data.polygons)
        only(o); m = o.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, FACES[key] / n)
        while o.modifiers[0].name != m.name: bpy.ops.object.modifier_move_up(modifier='d')
        bpy.ops.object.modifier_apply(modifier='d')
    if key in BAKE:
        only(o)
        for l in list(o.data.uv_layers): o.data.uv_layers.remove(l)
        o.data.uv_layers.new(name='UVMap')
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=.8, island_margin=.004, area_weight=.3); bpy.ops.object.mode_set(mode='OBJECT')
        im = bpy.data.images.new('T_' + o.name, BAKE[key], BAKE[key]); im.colorspace_settings.name = 'sRGB'
        # the ink hull must not take part in the bake
        ol = o.modifiers.get('Outline'); ink = None
        if ol:
            keep = {p: getattr(ol, p) for p in ('thickness', 'offset', 'use_flip_normals', 'use_rim', 'material_offset', 'use_even_offset', 'vertex_group')}
            o.modifiers.remove(ol); ink = o.data.materials.pop(index=len(o.data.materials) - 1)
        for src in {m for m in o.data.materials if m}:            # a part may carry several materials (lining + outside, joined trims): all go into one image
            nd = src.node_tree.nodes.new('ShaderNodeTexImage'); nd.image = im; src.node_tree.nodes.active = nd
        bpy.ops.object.bake(type='EMIT'); im.pack()
        m = bpy.data.materials.new('M_' + o.name); m.use_nodes = True; m.use_backface_culling = True; N, L = m.node_tree.nodes, m.node_tree.links; N.clear()
        t = N.new('ShaderNodeTexImage'); t.image = im; e = N.new('ShaderNodeEmission'); u = N.new('ShaderNodeOutputMaterial'); L.new(t.outputs[0], e.inputs[0]); L.new(e.outputs[0], u.inputs[0])
        o.data.materials.clear(); o.data.materials.append(m); o.data.polygons.foreach_set('material_index', [0] * len(o.data.polygons)); o.data.update()
        if ink:
            o.data.materials.append(ink); ol = o.modifiers.new('Outline', 'SOLIDIFY')
            for p, v in keep.items(): setattr(ol, p, v)
    print('done', o.name, len(o.data.polygons), flush=True)
root = D.new('Character', None); sc.collection.objects.link(root)
for o in D:
    if o.type == 'MESH': o.parent = root
bpy.ops.file.pack_all()
try: bpy.ops.outliner.orphans_purge(do_recursive=True)
except Exception as e: print(e)
sc.render.engine = 'BLENDER_EEVEE'
bpy.ops.wm.save_as_mainfile(filepath=OUT + '.blend', compress=True)
bpy.ops.object.select_all(action='DESELECT')
for o in D:
    if o.type in ('MESH', 'EMPTY'): o.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT + '.glb', export_apply=True, use_selection=True, export_yup=True, export_animations=False, export_image_format=CFG.get('image', 'AUTO'), export_image_quality=92)
sys.path.insert(0, HERE); import unlit; unlit.convert(OUT + '.glb')
print('tris', sum(len(p.vertices) - 2 for o in D if o.type == 'MESH' for p in o.data.polygons), 'glb MB', os.path.getsize(OUT + '.glb') / 1e6)

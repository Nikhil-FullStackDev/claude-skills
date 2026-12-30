"""blender -b standing.blend --python build_anim.py : armature, weights, baked keys, matched camera -> anim/work/anim.blend"""
import bpy,numpy as np; from mathutils import Matrix,Vector
z=np.load('anim/work/rig.npz',allow_pickle=False); B=[str(b) for b in z['bones']]; par=[str(p) for p in z['par']]; H=z['heads']; G=z['G'].copy(); WALK=z['walk']; G[:,:,:2,3]+=WALK[:,None]; fr=z['fr']; D=bpy.data; sc=bpy.context.scene
ad=D.armatures.new('Rig'); A=D.objects.new('Rig',ad); sc.collection.objects.link(A); bpy.context.view_layer.objects.active=A; bpy.ops.object.mode_set(mode='EDIT')
tip={'pelvis':'spine','spine':'chest','chest':'neck','neck':'head'}
for s in 'RL': tip.update({'uparm'+s:'forearm'+s,'forearm'+s:'hand'+s,'thigh'+s:'shin'+s,'shin'+s:'foot'+s})
for b,h in zip(B,H):
    e=ad.edit_bones.new(b); e.head=h; t=Vector(H[B.index(tip[b])]) if b in tip else Vector(h)+Vector((0,0,.12 if b=='head' else 0))+Vector((0,-.12,-.06) if b.startswith('foot') else (0,0,-.07) if b!='head' else (0,0,.1)); e.tail=t if (t-e.head).length>.02 else e.head+Vector((0,0,.05))
for b,p in zip(B,par):
    if p: ad.edit_bones[b].parent=ad.edit_bones[p]
bpy.ops.object.mode_set(mode='OBJECT'); ad.display_type='STICK'
# coat tail: copy of the lower part of the back sheet, hung from the pelvis (see rig.py)
import bmesh
cb=D.objects['CoatBack']; ct=cb.copy(); ct.data=cb.data.copy(); ct.name='CoatTail'; ct.data.name='CoatTail'; sc.collection.objects.link(ct); bm=bmesh.new(); bm.from_mesh(ct.data); bm.verts.ensure_lookup_table(); keep=z['tail_keep']
bmesh.ops.delete(bm,geom=[v for v in bm.verts if not keep[v.index]],context='VERTS'); bm.to_mesh(ct.data); bm.free(); assert len(ct.data.vertices)==len(z['tail_P']); ct.data.vertices.foreach_set('co',z['tail_P'].ravel()); ct.data.update()
# ribbon: double band made in rig.py, cel shaded with a darker fold that wanders along it
def flat(n,c):
    m=D.materials.new(n); m.use_nodes=True; m.use_backface_culling=True; N,L=m.node_tree.nodes,m.node_tree.links; N.clear(); e=N.new('ShaderNodeEmission'); lin=[((int(c[i:i+2],16)/255+.055)/1.055)**2.4 for i in(1,3,5)]; e.inputs[0].default_value=(*lin,1); u=N.new('ShaderNodeOutputMaterial'); L.new(e.outputs[0],u.inputs[0]); return m
me=D.meshes.new('Ribbon'); me.from_pydata([tuple(map(float,p)) for p in z['rib_P']],[],[tuple(map(int,q)) for q in z['rib_F']]); me.update(); rb=D.objects.new('Ribbon',me); sc.collection.objects.link(rb)
ink=cb.modifiers['Outline'] if 'Outline' in cb.modifiers else [m for m in cb.modifiers if m.type=='SOLIDIFY'][0]
for m in(flat('RibbonRed','#8c1c28'),flat('RibbonShade','#54101a'),cb.data.materials[len(cb.data.materials)-1]): me.materials.append(m)
for f in me.polygons:
    f.use_smooth=True; j=f.index%4; f.material_index=int(j==3) if f.index<360 else int(j!=0)   # one side red with a shaded edge, the other in shade
m=rb.modifiers.new('Outline','SOLIDIFY')
for p in('thickness','offset','use_flip_normals','use_rim','use_even_offset'): setattr(m,p,getattr(ink,p))
m.material_offset=2
# collar and neck band of the clip instead of the drawn ones (collar.py)
MC=dict(Collar=('col',[('CollarRed','#86202b'),('CollarShade','#561520'),('CollarBlack','#17161b'),('CollarEdge','#a8323d')]),NeckGuard=('grd',[('BandBlack','#1d1c23'),('BandDark','#111015'),('BandSeam','#4a2329')]))
for nm,(k,cs) in MC.items():
    o=D.objects[nm]; ol=[m for m in o.modifiers if m.type=='SOLIDIFY'][0]; im=o.data.materials[len(o.data.materials)-1]; me=D.meshes.new(nm+'_clip'); me.from_pydata([tuple(map(float,p)) for p in z[k+'_P']],[],[tuple(map(int,q)) for q in z[k+'_F']]); me.update()
    for c in cs: me.materials.append(flat(*c))
    me.materials.append(im); me.polygons.foreach_set('material_index',z[k+'_M'].astype(np.int32)); me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool)); o.data=me; o.vertex_groups.clear(); ol.material_offset=len(cs)
for o in list(D.objects):
    if o.type!='MESH': continue
    M=z['W_'+o.name]; vg={}
    for j in np.nonzero(M.max(0)>.002)[0]:
        g=o.vertex_groups.new(name=B[j]); c=np.round(M[:,j],3)
        for v in np.unique(c[c>.002]): g.add(np.nonzero(c==v)[0].tolist(),float(v),'REPLACE')
    m=o.modifiers.new('Rig','ARMATURE'); m.object=A
    while o.modifiers[0].name!='Rig': bpy.context.view_layer.objects.active=o; bpy.ops.object.modifier_move_up(modifier='Rig')
    o.parent=A
# hands with jointed fingers instead of the drawn fists (handbuild.py, handaim.py)
import sys,os; sys.path.insert(0,'anim'); import handpose; g=handpose.geo(); him=D.images.load(os.path.abspath('anim/hand.png')); him.name='hand.png'; him.pack(); hm=D.materials.new('HandSkin'); hm.use_nodes=True; hm.use_backface_culling=True; N,L=hm.node_tree.nodes,hm.node_tree.links; N.clear(); e_=N.new('ShaderNodeEmission'); t_=N.new('ShaderNodeTexImage'); t_.image=him; q_=N.new('ShaderNodeOutputMaterial'); L.new(t_.outputs[0],e_.inputs[0]); L.new(e_.outputs[0],q_.inputs[0])
for i,s in enumerate('RL'):
    h=[D.objects[q] for q in('Hand_R','Hand_L') if (D.objects[q].data.vertices[0].co.x<0)==(s=='R')][0]; ink=[m for m in h.modifiers if m.type=='SOLIDIFY'][0]; im=h.data.materials[len(h.data.materials)-1]; F_=handpose.frame(s,z['rW'][i],z['rF'][i]); V=z['rW'][i]+handpose.cuff(g['V'],s)@F_.T; Fc=g['F'].tolist(); UV=g['UV'].astype(float)
    if np.linalg.det(F_)<0: Fc=[q[::-1] for q in Fc]; UV=UV[:,::-1]
    me=D.meshes.new('Fingers_'+s); me.from_pydata(V.tolist(),[],Fc); me.uv_layers.new(name='UV').data.foreach_set('uv',UV.ravel()); me.materials.append(hm); me.materials.append(im); me.polygons.foreach_set('use_smooth',np.ones(len(Fc),bool)); o=D.objects.new('Fingers_'+s,me); sc.collection.objects.link(o)
    W_=g['W'].copy(); np.put_along_axis(W_,np.argsort(-W_,1)[:,4:],0,1); W_/=W_.sum(1,keepdims=True)
    for k,b in enumerate([*('f'+q+s for q in handpose.BN),'hand'+s]):
        v_=np.nonzero(W_[:,k]>.002)[0]; vg=o.vertex_groups.new(name=b); [vg.add([int(v)],float(W_[v,k]),'REPLACE') for v in v_]
    m=o.modifiers.new('Rig','ARMATURE'); m.object=A; m=o.modifiers.new('Outline','SOLIDIFY')
    for p in('offset','use_flip_normals','use_rim','use_even_offset'): setattr(m,p,getattr(ink,p))
    m.thickness=ink.thickness*(1 if h.data.materials[0].name.startswith('HandSkin') else .6); m.material_offset=1; o.parent=A
[D.objects.remove(D.objects[q]) for q in("Hand_R","Hand_L")]
# plain lining on the front panels
for nm in('M_CoatFront','M_CoatRight'):
    im=[q.image for q in D.materials[nm].node_tree.nodes if q.type=='TEX_IMAGE'][0]; a=np.empty(len(im.pixels),np.float32); im.pixels.foreach_get(a); a=a.reshape(-1,4); m=(a[:,0]>.2)&(a[:,0]>2.6*a[:,1])&(a[:,2]<a[:,0]*.6); a[m,:3]=(.45,.095,.13); im.pixels.foreach_set(a.ravel()); im.update(); im.pack()
# keys: global matrices -> local basis
rest=[ad.bones[b].matrix_local.copy() for b in B]; pi=[B.index(p) if p else -1 for p in par]; act=D.actions.new('Fight'); A.animation_data_create(); A.animation_data.action=act
RM=np.array([np.array(m) for m in rest]); PM=np.einsum('nbij,bjk->nbik',G.astype(float),RM); inv=np.linalg.inv
n=len(fr); T0=62
for i,b in enumerate(B):
    pb=A.pose.bones[b]; pb.rotation_mode='QUATERNION'
    if pi[i]>=0: rl=inv(RM[pi[i]])@RM[i]; L=inv(PM[:,pi[i]]@rl)@PM[:,i]
    else: L=inv(RM[i])@PM[:,i]
    q=[]; lo=L[:,:3,3]
    for k in range(n):
        t=Matrix(L[k,:3,:3].tolist()).to_quaternion()
        if q and t.dot(q[-1])<0: t.negate()
        q.append(t)
    sk=z['scale'][:,i]; ex=[('scale',np.repeat(sk[:,None],3,1))] if sk.min()<1 else []
    for path,arr in(*ex,('location',lo),('rotation_quaternion',np.array([list(t) for t in q]))):
        for c in range(arr.shape[1]):
            fc=act.fcurve_ensure_for_datablock(A,f'pose.bones["{b}"].{path}',index=c) if hasattr(act,'fcurve_ensure_for_datablock') else act.fcurves.new(f'pose.bones["{b}"].{path}',index=c)
            fc.keyframe_points.add(n); co=np.empty(2*n); co[::2]=fr; co[1::2]=arr[:,c]; fc.keyframe_points.foreach_set('co',co); fc.keyframe_points.foreach_set('interpolation',[1]*n); fc.update()
cd=D.cameras.new('ClipCam'); cam=D.objects.new('ClipCam',cd); sc.collection.objects.link(cam); cam.location=(0,-3.5,.55); cam.rotation_euler=(np.pi/2,0,0); sc.camera=cam; cd.sensor_width=36; cd.clip_start=.05
for k in range(n): f=float(z['f'][k]); hz=float(z['g'][k])-f*.55/3.5; cd.lens=f*36/768; cd.shift_y=(hz-256)/768; cd.keyframe_insert('lens',frame=int(fr[k])); cd.keyframe_insert('shift_y',frame=int(fr[k])); cam.location=(WALK[k,0],-3.5+WALK[k,1],.55); cam.keyframe_insert('location',frame=int(fr[k]))
# face: three drawings on the one material, switched by keyed factors (export.py puts the single picture back for the .glb)
import sys,os; sys.path.insert(0,'anim'); from facetrack import TRACK
if not os.path.exists('anim/viewer/face_narrow.png'): sys.exit('make the half-shut eyes first: python anim/facetrack.py FACE.png anim/viewer/face_narrow.png')
fm=D.materials['Face'].node_tree; em=[q for q in fm.nodes if q.type=='EMISSION'][0]; base=[q for q in fm.nodes if q.type=='TEX_IMAGE'][0]; out=base.outputs[0]; ni=D.images.load(os.path.abspath('anim/viewer/face_narrow.png')); ni.name='face_narrow.png'; ni.pack(); ni.colorspace_settings.name=base.image.colorspace_settings.name
for nm,im in(('narrow',ni),('calm',D.images['face_calm.png'])):
    t=fm.nodes.new('ShaderNodeTexImage'); t.image=im; t.interpolation=base.interpolation; t.extension=base.extension; mx=fm.nodes.new('ShaderNodeMix'); mx.data_type='RGBA'; mx.name='Face '+nm; so=mx.inputs[0]
    for l in base.inputs[0].links: fm.links.new(l.from_socket,t.inputs[0])
    fm.links.new(out,mx.inputs[6]); fm.links.new(t.outputs[0],mx.inputs[7]); out=mx.outputs[2]
    for f0,e in TRACK: so.default_value=float(e==nm); so.keyframe_insert('default_value',frame=f0)
    an=fm.animation_data; bag=[an.action] if hasattr(an.action,'fcurves') else [c for l in an.action.layers for st in l.strips for c in st.channelbags]
    for c in bag:
        for fc in c.fcurves:
            for kp in fc.keyframe_points: kp.interpolation='CONSTANT'
fm.links.new(out,em.inputs[0])
sc.frame_start,sc.frame_end=0,360; sc.render.fps=24; sc.render.resolution_x,sc.render.resolution_y,sc.render.resolution_percentage=768,512,100
sc.view_settings.view_transform='Standard'; sc.render.film_transparent=True
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath('//')+'../../anim/work/anim.blend' if False else __import__('os').path.abspath('anim/work/anim.blend')); print('SAVED',len(B),'bones')

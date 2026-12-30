import sys,os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import bpy,numpy as np,math; bpy.ops.wm.read_factory_settings(use_empty=True)
import build_geo as B, hair, paint, time
from build_geo import S,X0,Y0,Z0
OUT=sys.argv[-1]; M=paint.masks(); [paint.face(e) for e in ('neutral','angry','focused','surprised','smirk','calm')];paint.neck();paint.hairtex();paint.shoetex()
D=bpy.data.objects
B.build_shirt();B.build_pants();B.build_head();B.build_neck();hair.build_hair()
for s in(1,-1): B.build_arm(s);B.build_ear(s);B.build_shoe(s)
def arr(ob,what='co'):
    a=np.empty(len(ob.data.vertices)*3); (ob.data.vertices if what=='co' else ob.data.vertex_normals).foreach_get('co' if what=='co' else 'vector',a); return a.reshape(-1,3)
def samp(m,px,py):
    x=np.clip(px,0,m.shape[1]-1.01);y=np.clip(py,0,m.shape[0]-1.01);i,j=x.astype(int),y.astype(int);f,g=x-i,y-j
    return (m[j,i]*(1-f)+m[j,i+1]*f)*(1-g)+(m[j+1,i]*(1-f)+m[j+1,i+1]*f)*g
def relief(name,part,amt):                         # push the drawn fold shadows into the surface
    o=D[name];P=arr(o)/S;N=arr(o,'n');r=(Z0-P[:,2]-paint.ROWS[0])*paint.UP;d=0;W=0
    for v,w,px in(('front',np.maximum(-N[:,1],0)**3,P[:,0]+X0),('back',np.maximum(N[:,1],0)**3,654-P[:,0]),('side',np.abs(N[:,0])**3,Y0-P[:,1])):
        m=paint.blur(np.clip(M[v,part][...,0],0,1)[::1],7); d=d+w*samp(m,(px-paint.VIEWS[v][0])*paint.UP,r);W=W+w
    r0=Z0-P[:,2]; ax=np.abs(P[:,0]); e=np.clip((383-r0)/7,0,1)*np.maximum(np.clip((ax-42)/14,0,1),np.clip((r0-184)/10,0,1)) if part=='shirt' else np.clip((792-r0)/14,0,1); d=d*e
    P=P-N*(d/np.maximum(W,1e-6)*amt)[:,None]; o.data.vertices.foreach_set('co',(P*S).ravel()); o.data.update()
def rim(name,sel,it):                              # extra smoothing on a thin cut edge
    o=D[name];r=Z0-arr(o)[:,2]/S;ax=np.abs(arr(o)[:,0])/S; w=sel(r,ax); g=o.vertex_groups.new(name='rim')
    for i in np.where(w)[0]: g.add([int(i)],1,'REPLACE')
    m=o.modifiers.new('r','SMOOTH');m.iterations=it;m.factor=.5;m.vertex_group='rim'; bpy.context.view_layer.objects.active=o; bpy.ops.object.modifier_apply(modifier='r'); o.vertex_groups.clear()
rim('Shirt',lambda r,ax:(r<190)&(ax<46),90); rim('Shirt',lambda r,ax:r>383,10);rim('Shirt',lambda r,ax:(ax>58)&(r>243),12)
relief('Arm_R','skin',.9);relief('Arm_L','skin',.9)          # muscle and tendon grooves
relief('Shirt','shirt',1.5);relief('Pants','pants',1.9)
# ---------- materials
def img(p,cs='sRGB'): i=bpy.data.images.load(os.path.join(paint.TEX,p)); i.colorspace_settings.name=cs; return i
def newmat(n):
    m=bpy.data.materials.new(n); m.use_nodes=True; m.node_tree.nodes.clear(); m.use_backface_culling=True; return m,m.node_tree.nodes,m.node_tree.links
def texmat(n,image):
    m,N,L=newmat(n); t=N.new('ShaderNodeTexImage');t.image=image;e=N.new('ShaderNodeEmission');o=N.new('ShaderNodeOutputMaterial');L.new(t.outputs[0],e.inputs[0]);L.new(e.outputs[0],o.inputs[0]); return m
def flat(n,h):
    m,N,L=newmat(n); e=N.new('ShaderNodeEmission');o=N.new('ShaderNodeOutputMaterial'); c=paint.hexc(h); lin=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4); e.inputs[0].default_value=(*lin,1);L.new(e.outputs[0],o.inputs[0]); m['hex']=h; return m
def lin(h): c=paint.hexc(h); return (*np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4),1)
def proj(n,imgs,cols,enc,shape=.10,soft=(.12,.95),nattr=None):
    """blend front/back/side drawings by normal, then threshold -> crisp cel edges with no projection seams.
    imgs: view->(image,x0,x1,y0,y1) in that view's own px"""
    m,N,L=newmat(n); geo=N.new('ShaderNodeNewGeometry')
    def mth(op,a,b=None,c=None):
        q=N.new('ShaderNodeMath');q.operation=op
        for i,v in enumerate((a,b,c)):
            if v is None: continue
            if isinstance(v,(int,float)): q.inputs[i].default_value=v
            else: L.new(v,q.inputs[i])
        return q.outputs[0]
    sp=N.new('ShaderNodeSeparateXYZ');L.new(geo.outputs['Position'],sp.inputs[0]); sn=N.new('ShaderNodeSeparateXYZ');na=N.new('ShaderNodeAttribute');na.attribute_name=nattr or '';L.new(na.outputs['Vector'] if nattr else geo.outputs['Normal'],sn.inputs[0])
    X,Y,Z=(mth('DIVIDE',sp.outputs[i],S) for i in range(3)); nx,ny,nz=sn.outputs; R=mth('SUBTRACT',float(Z0),Z)
    P3=lambda a:mth('POWER',mth('MAXIMUM',a,0.0),3.0)
    w=dict(front=P3(mth('MULTIPLY',ny,-1.0)),back=P3(ny),side=P3(mth('ABSOLUTE',nx))); u=dict(front=mth('ADD',X,X0),back=mth('SUBTRACT',654.0,X),side=mth('SUBTRACT',float(Y0),Y))
    tot=mth('ADD',mth('ADD',mth('ADD',w['front'],w['back']),w['side']),1e-5); acc=[None,None]
    for v,(im,x0,x1,y0,y1) in imgs.items():
        cx=N.new('ShaderNodeCombineXYZ');L.new(mth('DIVIDE',mth('SUBTRACT',u[v],float(x0)),float(x1-x0)),cx.inputs[0]);L.new(mth('SUBTRACT',1.0,mth('DIVIDE',mth('SUBTRACT',R,float(y0)),float(y1-y0))),cx.inputs[1])
        t=N.new('ShaderNodeTexImage');t.image=im;t.extension='EXTEND';t.interpolation='Cubic';L.new(cx.outputs[0],t.inputs[0]);s=N.new('ShaderNodeSeparateColor');L.new(t.outputs[0],s.inputs[0])
        for i in(0,1): q=mth('MULTIPLY',mth('DIVIDE',w[v],tot),s.outputs[i]); acc[i]=q if acc[i] is None else mth('ADD',acc[i],q)
    at=N.new('ShaderNodeAttribute');at.attribute_name='shade'; k,o=enc
    val=[mth('DIVIDE',mth('SUBTRACT',a,o),k) for a in acc]; val[0]=mth('ADD',val[0],at.outputs['Fac'])
    def step(v,a,b): r=N.new('ShaderNodeMapRange');r.interpolation_type='SMOOTHSTEP';r.inputs[1].default_value=a;r.inputs[2].default_value=b;L.new(v,r.inputs[0]);return r.outputs[0]
    def mix(f,a,b):
        q=N.new('ShaderNodeMix');q.data_type='RGBA';L.new(f,q.inputs[0])
        for i,c in((6,a),(7,b)):
            if isinstance(c,tuple): q.inputs[i].default_value=c
            else: L.new(c,q.inputs[i])
        return q.outputs[2]
    c=mix(step(val[0],*soft),lin(cols[0]),lin(cols[1])); c=mix(step(val[1],.2,.7),c,lin(cols[2]))
    # gentle form light so the volume reads
    lam=mth('ADD',mth('ADD',mth('MULTIPLY',nx,-.35),mth('MULTIPLY',ny,-.55)),mth('MULTIPLY',nz,.6)); f=mth('ADD',mth('MULTIPLY',lam,shape),1.0-shape*.35)
    h=N.new('ShaderNodeVectorMath');h.operation='SCALE';L.new(c,h.inputs[0]);L.new(f,h.inputs['Scale']); e=N.new('ShaderNodeEmission');L.new(h.outputs[0],e.inputs[0]);ou=N.new('ShaderNodeOutputMaterial');L.new(e.outputs[0],ou.inputs[0]); return m
def maskset(p): return {v:(img(f'mask_{p}_{v}.png','Non-Color'),*paint.VIEWS[v],*paint.ROWS) for v in paint.VIEWS}
OC=(paint.OR,paint.OR_S,paint.OR_L);SC=(paint.SKIN,paint.SKIN_S,paint.SKIN_L)
def setm(n,m): D[n].data.materials.clear();D[n].data.materials.append(m)
setm('Shirt',proj('Shirt',maskset('shirt'),OC,(.6,.2)));setm('Pants',proj('Pants',maskset('pants'),OC,(.6,.2)))
sk=proj('ArmSkin',maskset('skin'),SC,(.6,.2),.08); 
nk={'front':(img('neck_front.png','Non-Color'),X0-50,X0+50,110,190),'side':(img('neck_side.png','Non-Color'),385,455,110,190),'back':(img('neck_back.png','Non-Color'),604,704,110,190)}
nm=proj('NeckSkin',nk,SC,(1.,0.),.06); blk=bpy.data.images.new('none',4,4); blk.generated_color=(0,0,0,1); blk.colorspace_settings.name='Non-Color'
em=proj('EarSkin',{v:(blk,0,1,0,1) for v in('front','side','back')},SC,(1.,0.),.06); setm('Neck',nm)
for q in'RL': setm('Arm_'+q,sk);setm('Ear_'+q,em)
# ear: inner bowl painted in shade, computed from cavity depth
for nm_,reach,gain in(('Ear_R',7,2.1),('Ear_L',7,2.1),('Arm_R',4.5,.3),('Arm_L',4.5,.3)):
    q=nm_[-1]; o=D[nm_];P=arr(o)/S;N=arr(o,'n'); import mathutils
    bv=mathutils.bvhtree.BVHTree.FromObject(o,bpy.context.evaluated_depsgraph_get()); occ=[]; a=o.data.attributes.new('shade','FLOAT','POINT'); val=[]
    sg=-1 if q=='R' else 1
    for p,n in zip(P,N):
        c=0
        if p[2]>Z0-404 and reach<6: val.append(0);occ.append(0);continue
        for dv in((.0,0,1),(0,-1,.2),(0,1,.2),(0,-.5,.9),(0,.5,.9)):
            d=mathutils.Vector((n[0]*.5+dv[0]+sg*.25,n[1]*.5+dv[1],n[2]*.5+dv[2])).normalized(); h=bv.ray_cast(mathutils.Vector((p+n*.25)*S),d,reach*S); c+=h[0] is not None
        val.append(c/5*gain); occ.append(c/5)
    a.data.foreach_set('value',val)
    if nm_[:3]=='Arm':                              # no ink inside the curled fist
        g=o.vertex_groups.new(name='ink')
        for i,c in enumerate(occ): g.add([i],float(np.clip(1.15-2.2*c,0,1)),'REPLACE')
o=D['Head'];P=arr(o)/S;li=np.empty(len(o.data.loops),int);o.data.loops.foreach_get('vertex_index',li);x0,x1,y0,y1=paint.FACE
uv=np.stack([(P[:,0]-x0)/(x1-x0),1-(Z0-P[:,2]-y0)/(y1-y0)],1); uv[P[:,1]>B.sy(405.)]=[.02,.02]; o.data.uv_layers.new(name='UVMap').data.foreach_set('uv',uv[li].ravel())
setm('Head',texmat('Face',img('face.png')))
for e in('angry','focused','surprised','smirk','calm'): texmat('Face_'+e,img(f'face_{e}.png')).use_fake_user=True
hm=texmat('Hair',img('hair.png'));setm('HairCap',hm)
o=D['Hair'];P=arr(o)/S; q=P-np.array([0,hair.YC,hair.ZC-6]); q/=np.linalg.norm(q,axis=1)[:,None]      # smooth skull direction, so neighbouring locks blend views alike
q=.75*q+.25*arr(o,'n'); o.data.attributes.new('hn','FLOAT_VECTOR','POINT').data.foreach_set('vector',q.ravel())
himg=lambda v:img(os.path.join('..',f'ref_hair_{v}.png'),'Non-Color')
setm('Hair',proj('HairProj',{v:(himg(v),x,x+110,35,145) for v,x in(('front',135),('side',376),('back',599))},('#31261f','#130c0a','#62524a'),(1.,0.),.10,(.05,1.),'hn'))
um,som,bk,lc=texmat('ShoeUpper',img('upper.png')),texmat('ShoeSole',img('sole.png')),flat('ShoeDark','#a8441a'),flat('Laces','#1c1716')
for q in'RL': setm('Upper_'+q,um);setm('Sole_'+q,som);setm('Bed_'+q,bk);setm('Laces_'+q,lc)
ink=flat('Outline',paint.INK)
def outline(n,t):                                    # inverted hull ink line
    o=D[n];o.data.materials.append(ink);m=o.modifiers.new('Outline','SOLIDIFY');m.thickness=t*S;m.offset=1;m.use_flip_normals=True;m.use_rim=False;m.material_offset=len(o.data.materials)-1
    if 'ink' in o.vertex_groups: m.vertex_group='ink'
    if n in('Laces_R','Laces_L','Hair'): m.use_even_offset=False
TH=dict(Shirt=.72,Pants=.72,Head=.52,Neck=.55,Hair=.46)
for o in list(D):
    if o.type=='MESH' and not o.name.startswith(('Bed','HairCap')): outline(o.name,TH.get(o.name,{'Arm':.66,'Ear':.38,'Sol':.62,'Upp':.55,'Lac':.28}.get(o.name[:3],.4)))
bpy.ops.wm.save_as_mainfile(filepath=OUT+'.blend')

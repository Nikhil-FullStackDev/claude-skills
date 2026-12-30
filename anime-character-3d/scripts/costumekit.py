"""Costume tools on top of sdfkit: picture-projected cel materials, relief trims cut from colour masks, flowing cloth sheets.
All positions are picture pixels: x = col - X0, y = back(+), z = Z0 - row."""
import bpy, numpy as np, math, os
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
import sdfkit as k
W=''; BOX={}; SD=None; PIC=(1024,1536)
def lin(h): c=np.array([int(h[i:i+2],16)/255 for i in(1,3,5)]); return (*np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4),1)
CLOTH=('#121115','#1b191d','#242227'); RED=('#3d0a10','#6d1219','#8f1f28'); GOLD=('#5f4119','#b48a3c','#e8cd7c'); HAIR=('#100d0d','#28221f','#3d3532'); SKINP=('#b97c5c','#d9a27e','#ecb994'); BELT=('#1d1214','#43181d','#5d232a')
def material(name,pal,tex=None,noise=1.,nattr=None,front=(.30,.35),border=None,bw=15,scale=.0075,fold=False,wrap=None,rest=False,face=-1):
    """front-facing surface shows the drawing (tex); everything else gets crisp 3-tone cel shading from form light + 3D noise, so there are no seams or smears"""
    m=bpy.data.materials.new(name); m.use_nodes=True; m.use_backface_culling=True; N,L=m.node_tree.nodes,m.node_tree.links; N.clear()
    def mt(op,a,b=None):
        q=N.new('ShaderNodeMath'); q.operation=op
        for i,v in enumerate((a,b)):
            if v is None: continue
            if isinstance(v,(int,float)): q.inputs[i].default_value=v
            else: L.new(v,q.inputs[i])
        return q.outputs[0]
    def step(v,a,b): r=N.new('ShaderNodeMapRange'); r.interpolation_type='SMOOTHSTEP'; r.inputs[1].default_value=a; r.inputs[2].default_value=b; L.new(v,r.inputs[0]); return r.outputs[0]
    def mix(f,a,b):
        q=N.new('ShaderNodeMix'); q.data_type='RGBA'; L.new(f,q.inputs[0])
        for i,c in((6,a),(7,b)):
            if isinstance(c,tuple): q.inputs[i].default_value=c
            else: L.new(c,q.inputs[i])
        return q.outputs[2]
    ge=N.new('ShaderNodeNewGeometry'); sp=N.new('ShaderNodeSeparateXYZ'); rp=N.new('ShaderNodeAttribute') if rest else None
    if rest: rp.attribute_name='rest'                # part was moved after modelling (see move): keep the picture glued to it
    L.new(rp.outputs['Vector'] if rest else ge.outputs['Position'],sp.inputs[0]); sn=N.new('ShaderNodeSeparateXYZ')
    if nattr: at=N.new('ShaderNodeAttribute'); at.attribute_name=nattr; L.new(at.outputs['Vector'],sn.inputs[0])
    else: L.new(ge.outputs['Normal'],sn.inputs[0])
    X,Y,Z=(mt('DIVIDE',sp.outputs[i],k.S) for i in range(3)); nx,ny,nz=sn.outputs
    lam=mt('ADD',mt('ADD',mt('MULTIPLY',nx,-.35),mt('MULTIPLY',mt('ABSOLUTE',ny),.35)),mt('MULTIPLY',nz,.6)); v=lam
    if noise:
        c=N.new('ShaderNodeCombineXYZ'); L.new(mt('MULTIPLY',X,scale),c.inputs[0]); L.new(mt('MULTIPLY',Y,scale),c.inputs[1]); L.new(mt('MULTIPLY',Z,scale*.45),c.inputs[2])
        if fold: at=N.new('ShaderNodeAttribute'); at.attribute_name='fold'; c=at      # folds that run down the cloth
        q=N.new('ShaderNodeTexNoise'); q.inputs['Detail'].default_value=.6; q.inputs['Distortion'].default_value=.7; L.new(c.outputs['Vector'],q.inputs['Vector']); v=mt('ADD',mt('MULTIPLY',lam,.45),mt('MULTIPLY',mt('SUBTRACT',q.outputs[0],.5),2.4*noise))
        col=mix(step(v,-.10,-.06),lin(pal[0]),lin(pal[1])); col=mix(step(v,.34,.38),col,lin(pal[2]))
    else: col=mix(step(v,-.06,.0),lin(pal[0]),lin(pal[1])); col=mix(step(v,.40,.46),col,lin(pal[2]))
    if wrap:                                       # extra side/back drawings: {view:(tex, scale, y or x offset, z of row0, row0)}
        w2=mt('POWER',mt('ABSOLUTE',nx),2.); wb=mt('POWER',mt('MAXIMUM',ny,0.),2.); c2=[]
        for vw,u in(('side',mt('MULTIPLY',Y,-1.)),('back',mt('MULTIPLY',X,-1.))):
            t,sc,off,zr,r0=wrap[vw]; x0,x1,y0,y1=BOX[t]; c=N.new('ShaderNodeCombineXYZ'); L.new(mt('DIVIDE',mt('SUBTRACT',mt('DIVIDE',mt('ADD',u,off),sc),x0),x1-x0),c.inputs[0]); L.new(mt('DIVIDE',mt('ADD',mt('DIVIDE',mt('SUBTRACT',Z,zr),sc),y1-r0),y1-y0),c.inputs[1]); i=N.new('ShaderNodeTexImage'); i.image=bpy.data.images.load(f'{W}/tex_{t}.png',check_existing=True); i.extension='EXTEND'; L.new(c.outputs[0],i.inputs[0]); c2.append(i.outputs[0])
        col=mix(step(mt('SUBTRACT',wb,w2),-.12,.12),c2[0],c2[1])
    if border:                                     # hem colour, from the distance to the sheet's edge
        at=N.new('ShaderNodeAttribute'); at.attribute_name='edge'; col=mix(step(at.outputs['Fac'],bw-.8,bw+.8),lin(border),col)
    if tex:
        x0,x1,y0,y1=BOX[tex]; c=N.new('ShaderNodeCombineXYZ'); L.new(mt('DIVIDE',mt('SUBTRACT',X,x0-k.X0),x1-x0),c.inputs[0]); L.new(mt('DIVIDE',mt('SUBTRACT',Z,k.Z0-y1),y1-y0),c.inputs[1])
        i=N.new('ShaderNodeTexImage'); i.image=bpy.data.images.load(f'{W}/tex_{tex}.png',check_existing=True); i.extension='EXTEND'; L.new(c.outputs[0],i.inputs[0]); col=mix(step(mt('MULTIPLY',ny,float(face)),*front),col,i.outputs[0])   # face=1: a drawing of the back
        if border and face>0: col=mix(step(at.outputs['Fac'],bw-.8,bw+.8),lin(border),col)
    e=N.new('ShaderNodeEmission'); L.new(col,e.inputs[0]); o=N.new('ShaderNodeOutputMaterial'); L.new(e.outputs[0],o.inputs[0]); return m
def move(ob,f=None):
    """shift a finished part by f(P)->offsets (picture px); its drawing stays glued on through the 'rest' attribute (material(rest=True))"""
    P=np.empty(len(ob.data.vertices)*3); ob.data.vertices.foreach_get('co',P); ob.data.attributes.new('rest','FLOAT_VECTOR','POINT').data.foreach_set('vector',P.astype(np.float32))
    if f: P=P.reshape(-1,3); P+=f(P/k.S)*k.S; ob.data.vertices.foreach_set('co',P.ravel()); ob.data.update()
    return ob
def mirror(ob,name,col):
    """copy of a finished part mirrored about a picture column (shoes); its drawing is mirrored with it"""
    o=ob.copy(); o.data=ob.data.copy(); o.name=name; bpy.context.scene.collection.objects.link(o); P=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',P); P=P.reshape(-1,3); P[:,0]=2*(col-k.X0)*k.S-P[:,0]; o.data.vertices.foreach_set('co',P.ravel()); o.data.flip_normals(); o.data.update(); return o
def mask(g,n):
    """signed distance of a picture mask, sampled on the grid's x-z plane"""
    d=SD[n]; x0,x1,y0,y1=SD[n+'_box']; c=(g.x+k.X0-x0)*2-.5; r=(k.Z0-g.z-y0)*2-.5; h,w=d.shape; c1=np.clip(c,0,w-1.01); r1=np.clip(r,0,h-1.01); i,j=c1.astype(int),r1.astype(int); f,q=c1-i,r1-j
    return (d[j,i]*(1-f)+d[j,i+1]*f)*(1-q)+(d[j+1,i]*(1-f)+d[j+1,i+1]*f)*q+(abs(c-c1)+abs(r-r1))/2
def plate(name,n,base,t=3.,bevel=.35,tmax=6.,y1=0.,depth=(-110,60),h=.9,sink=4.,rings=(),relax=3,ringt=2.,ext=(16,16),bars=()):
    """raised trim: the mask pushed out of the base volume, ridged along its middle; rings=(col0,row0,col1,row1,halfwidth) closes it round the back;
    ext=(left,right) px the ring runs forward past y1 to meet the front half (raise it where the drawn band stops short of the edge);
    bars=('h',side,xc,row,hw,ylo,yhi) or ('v',side,xc,row0,row1,yc,hw) bridge gaps on the side the picture cannot show; side -1 = picture left"""
    x0,x1,a,b=SD[n+'_box']; lo=[x0-k.X0,depth[0],k.Z0-b]; hi=[x1-k.X0,depth[1],k.Z0-a]
    for ring in rings: lo[0]=min(lo[0],ring[0]-k.X0-14); hi[0]=max(hi[0],ring[2]-k.X0+14); lo[2]=min(lo[2],k.Z0-max(ring[1],ring[3])-ring[4]-4); hi[2]=max(hi[2],k.Z0-min(ring[1],ring[3])+ring[4]+4)
    g=k.Grid(lo,hi,h); B=base(g); p=mask(g,n); y1=y1(g) if callable(y1) else y1; d=k.smax(k.smax(B-np.minimum(t+bevel*np.maximum(-p,0),tmax),p,.8),g.y-y1,.5)
    for ring in rings:
        c0,r0,c1,r1,hw=ring; rt=min(t,ringt); rm=min(tmax,ringt+2); zc=k.Z0-(r0+(g.x+k.X0-c0)*(r1-r0)/(c1-c0)); q=np.abs(g.z-zc)-hw; e=np.where(g.x+k.X0<(c0+c1)/2,*ext); d=k.smin(d,k.smax(k.smax(B-np.minimum(rt+bevel*np.maximum(-q,0),rm),q,.8),y1-g.y-e,.5),3.)
    for b_ in bars:
        kind,sd,xc=b_[:3]
        if kind=='h': _,_,_,ro,hw,ya,yb=b_; q=np.abs(g.z-(k.Z0-ro))-hw; lim=np.maximum(ya-g.y,g.y-yb)
        else: _,_,_,ra,rb,yc,hw=b_; yc=yc(g) if callable(yc) else yc; q=np.abs(g.y-yc)-hw; lim=np.maximum(g.z-(k.Z0-ra),(k.Z0-rb)-g.z)
        d=k.smin(d,k.smax(k.smax(B-np.minimum(t+bevel*np.maximum(-q,0),tmax),k.smax(q,lim,1.),.8),-sd*(g.x+k.X0-xc),.5),3.)
    return k.to_mesh(name,g,k.smax(d,-(B+sink),.5),relax)
def curve(z,T):                                    # T: [[row,value],...] smoothly interpolated
    T=np.array(T,float); return k.interp(z,k.Z0-T[:,0],T[:,1],14)
def sheet(name,poly,depth,thick=2.6,step=9.,mats=(),ink=1.,flow=None,warp=None):
    """cloth: outline polygon (picture px) lifted to y=depth(x,z). mats=(front material, back material). warp(x,z)->new x re-hangs it; the drawing stays glued on (rest=True)"""
    P=np.array(poly,float); q=[]                   # even boundary spacing keeps the hem crisp
    for a,b in zip(P,np.roll(P,-1,0)): n=max(1,int(np.hypot(*(b-a))/step)); q+=[a+(b-a)*i/n for i in range(n)]
    Q=np.array(q); xs=np.arange(Q[:,0].min(),Q[:,0].max(),step); ys=np.arange(Q[:,1].min(),Q[:,1].max(),step); G=np.array([(x+(j%2)*step/2,y) for j,y in enumerate(ys) for x in xs])
    A,B=Q,np.roll(Q,-1,0); ab=B-A; ins=np.zeros(len(G),bool); D=np.full(len(G),1e9)
    for a,b_,v in zip(A,B,ab):
        c=(a[1]>G[:,1])!=(b_[1]>G[:,1])
        if v[1]: ins^=c&(G[:,0]<a[0]+(G[:,1]-a[1])*v[0]/v[1])
        t=np.clip(((G-a)@v)/(v@v+1e-9),0,1); D=np.minimum(D,np.hypot(*(G-a-t[:,None]*v).T))
    ok=ins&(D>step*.45); V=np.vstack([Q,G[ok]]); E=np.r_[np.zeros(len(Q)),D[ok]]; n=len(Q)
    vo,_,fo,ov,_,_=delaunay_2d_cdt([Vector(p) for p in V],[(i,(i+1)%n) for i in range(n)],[],1,1e-4); vo=np.array(vo); ed=np.array([E[o[0]] if o else 0 for o in ov])
    x,z=vo[:,0]-k.X0,k.Z0-vo[:,1]; rs=np.stack([x,0*x,z],1)*k.S if warp else None; x=warp(x,z) if warp else x; y=depth(x,z); fo=[tuple(f) for f in fo]; return finish(name,np.stack([x,y,z],1),fo,ed,thick,mats,ink,flow(x,z) if flow else None,rs)
def finish(name,V,F,ed,thick,mats,ink,fold=None,rest=None):
    ob=k.poly_mesh(name,V,F); me=ob.data
    if sum(f.normal.y*f.area for f in me.polygons)>0: me.flip_normals()
    me.attributes.new('edge','FLOAT','POINT').data.foreach_set('value',np.asarray(ed,np.float32))
    if fold is not None: me.attributes.new('fold','FLOAT_VECTOR','POINT').data.foreach_set('vector',np.asarray(fold,np.float32).ravel())
    if rest is not None: me.attributes.new('rest','FLOAT_VECTOR','POINT').data.foreach_set('vector',np.asarray(rest,np.float32).ravel())
    for m in mats: me.materials.append(m)
    bpy.context.view_layer.objects.active=ob; m=ob.modifiers.new('t','SOLIDIFY'); m.thickness=thick*k.S; m.offset=-1; m.use_even_offset=False; m.material_offset=1; m.material_offset_rim=1; bpy.ops.object.modifier_apply(modifier='t')
    if ink: k.outline(ob,ink,even=False)
    return ob
def strip(name,cols,nu=60,nv=16,sharp=(),**a):
    """cloth from columns ((col,row,y) bottom, (col,row,y) top): collars and capes. Repeat a column to get a sharp fold."""
    C=np.array(cols,float); t=np.linspace(0,len(C)-1,nu); t=np.unique(np.r_[t,np.arange(len(C))]); i=np.minimum(t.astype(int),len(C)-2); f=(t-i)[:,None,None]; R=C[i]*(1-f)+C[i+1]*f
    cut=[0,*sharp,len(C)-1]                       # smooth between folds, crisp at them
    for a_,b_ in zip(cut,cut[1:]):
        if b_-a_>1:
            for q_ in np.where((t>=a_)&(t<=b_))[0]: R[q_]=k.crom(C[a_:b_+1].reshape(b_-a_+1,6),(b_-a_)*40+1)[int(round((t[q_]-a_)*40))].reshape(2,3)
    V=[];ed=[]
    for r in R:
        for j in range(nv): u=j/(nv-1); p=r[0]*(1-u)+r[1]*u; V.append((p[0]-k.X0,p[2],k.Z0-p[1])); ed.append(min((1-u)*np.hypot(*(r[1]-r[0])[:2]),99))
    V=np.array(V); g=V.reshape(len(R),nv,3)
    for e in range(2):
        q=g if e==0 else g[::-1]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q.mean(1),axis=0),axis=1))]; s=s if e==0 else s[::-1]; ed=np.minimum(ed,np.repeat(s,nv))
    n=len(R); return finish(name,V,[(a_*nv+j,(a_+1)*nv+j,(a_+1)*nv+j+1,a_*nv+j+1) for a_ in range(n-1) for j in range(nv-1)],ed,**a)
def join(name,obs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs: o.select_set(True)
    bpy.context.view_layer.objects.active=obs[0]; bpy.ops.object.join(); o=bpy.context.view_layer.objects.active; o.name=name; return o

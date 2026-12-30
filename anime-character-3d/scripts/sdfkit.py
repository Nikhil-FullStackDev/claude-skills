"""Signed-distance modelling kit for Blender 5.x Python (uses its bundled numpy + openvdb).

Work in sheet pixels: X = character's left (+), Y = back (+), Z = up, Z = Z0 - sheet_row.
Call configure() first. Mesh vertices are multiplied by S (metres per sheet px) on creation."""
import bpy, openvdb, numpy as np
S = 1.0; X0 = Y0 = Z0 = 0.0
def configure(height_m, height_px, front_cx, side_cy, foot_row):
    global S, X0, Y0, Z0
    S, X0, Y0, Z0 = height_m / height_px, front_cx, side_cy, foot_row
row = lambda r: Z0 - np.asarray(r, float)          # sheet row -> z
fx = lambda p: np.asarray(p, float) - X0           # front-view column -> x
sy = lambda p: Y0 - np.asarray(p, float)           # side-view column (facing right) -> y
def smooth1(a,n):
    if n<1: return a
    k=np.hanning(2*n+3)[1:-1]; k/=k.sum(); return np.convolve(np.pad(a,n+0,mode='edge'),k,'valid')
def interp(z,Z,V,sm=0):
    Z=np.asarray(Z,float);V=np.asarray(V,float);o=np.argsort(Z)
    f=np.linspace(Z.min(),Z.max(),int((Z.max()-Z.min())*4)+2); v=smooth1(np.interp(f,Z[o],V[o]),int(sm*4))
    return np.interp(z,f,v)
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b+(a-b)*h-k*h*(1-h)
def smax(a,b,k): return -smin(-a,-b,k)
class Grid:
    def __init__(s,lo,hi,h):
        s.lo=np.array(lo,float);s.h=h
        ax=[np.arange(l,u+h,h) for l,u in zip(lo,hi)]
        s.x=ax[0][:,None,None];s.y=ax[1][None,:,None];s.z=ax[2][None,None,:];s.shape=tuple(map(len,ax))
def loft(g,rows,xl,xr,yf,yb,p=2.3,sm=1,cap=True,pz=None,cy=None):
    z=g.z; Z=row(rows); I=lambda v: interp(z,Z,v,sm)
    l,r,f,b=I(xl),I(xr),I(yf),I(yb)
    c=(l+r)/2; rx=np.maximum((r-l)/2,.3); m=(f+b)/2 if cy is None else I(cy)
    dy=g.y-m; ry=np.where(dy<0,np.maximum(m-f,.3),np.maximum(b-m,.3))
    n=(np.abs((g.x-c)/rx)**p+np.abs(dy/ry)**p)**(1/p)
    d=(n-1)*np.minimum(rx,ry)
    if cap: d=smax(smax(d,z-Z.max(),1.5),Z.min()-z,1.5)
    return d
def cone(g,a,b,ra,rb):
    a=np.array(a,float);b=np.array(b,float);ab=b-a
    px,py,pz=g.x-a[0],g.y-a[1],g.z-a[2]
    t=np.clip((px*ab[0]+py*ab[1]+pz*ab[2])/(ab@ab),0,1)
    return np.sqrt((px-t*ab[0])**2+(py-t*ab[1])**2+(pz-t*ab[2])**2)-(ra+(rb-ra)*t)
def to_mesh(name,g,d,smooth=6,fac=.5):
    d=np.broadcast_to(d,g.shape).astype(np.float32); d=np.clip(d,-4,4).copy()
    for ax in range(3):   # seal the borders
        for e in (0,-1): 
            i=[slice(None)]*3;i[ax]=e;d[tuple(i)]=4
    vg=openvdb.FloatGrid(4.0); vg.copyFromArray(d); p,q=vg.convertToQuads(0.0)
    p=(np.asarray(p)*g.h+g.lo)*S; q=np.asarray(q)
    me=bpy.data.meshes.new(name); me.from_pydata(p.tolist(),[],q[:,::1].tolist()); me.update()
    ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active=ob; ob.select_set(True)
    if smooth:
        m=ob.modifiers.new('s','SMOOTH');m.factor=fac;m.iterations=smooth;bpy.ops.object.modifier_apply(modifier='s')
    import bmesh; bm=bmesh.new(); bm.from_mesh(me)
    # drop floating crumbs, orient outward
    bm.verts.ensure_lookup_table(); seen=set(); comps=[]
    for v in bm.verts:
        if v.index in seen: continue
        st=[v];seen.add(v.index);c=[]
        while st:
            u=st.pop();c.append(u)
            for e in u.link_edges:
                w=e.other_vert(u)
                if w.index not in seen: seen.add(w.index);st.append(w)
        comps.append(c)
    big=max(map(len,comps))
    for c in comps:
        if len(c)<big*.02: bmesh.ops.delete(bm,geom=c,context='VERTS')
    bmesh.ops.recalc_face_normals(bm,faces=bm.faces); bm.to_mesh(me); bm.free()
    for f in me.polygons: f.use_smooth=True
    ob.select_set(False); return ob
def poly_mesh(name,V,F):
    me=bpy.data.meshes.new(name); me.from_pydata((np.asarray(V)*S).tolist(),[],F); me.update()
    for f in me.polygons: f.use_smooth=True
    ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob); return ob
def crom(P,n):
    P=np.asarray(P,float); Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); t=np.linspace(0,len(P)-1,n); o=[]
    for u in t:
        i=min(int(u),len(P)-2);f=u-i;a,b,c,d=Q[i:i+4]
        o.append(.5*((2*b)+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-a-3*c+d)*f**3))
    return np.array(o)

def ink_material(rgb=(.01,.005,.004)):
    m=bpy.data.materials.get('Outline') or bpy.data.materials.new('Outline'); m.use_nodes=True; N,L=m.node_tree.nodes,m.node_tree.links; N.clear()
    e=N.new('ShaderNodeEmission'); e.inputs[0].default_value=(*rgb,1); o=N.new('ShaderNodeOutputMaterial'); L.new(e.outputs[0],o.inputs[0]); m.use_backface_culling=True; return m
def outline(ob,px,even=True):
    """Inverted-hull ink line, px sheet pixels thick. Give the object its own material first (slot 0)."""
    ob.data.materials.append(ink_material()); m=ob.modifiers.new('Outline','SOLIDIFY'); m.thickness=px*S; m.offset=1
    m.use_flip_normals=True; m.use_rim=False; m.use_even_offset=even; m.material_offset=len(ob.data.materials)-1; return m
def flat_material(name,hexcol):
    c=np.array([int(hexcol[i:i+2],16)/255 for i in(1,3,5)]); lin=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
    m=bpy.data.materials.new(name); m.use_nodes=True; N,L=m.node_tree.nodes,m.node_tree.links; N.clear(); m.use_backface_culling=True
    e=N.new('ShaderNodeEmission'); e.inputs[0].default_value=(*lin,1); o=N.new('ShaderNodeOutputMaterial'); L.new(e.outputs[0],o.inputs[0]); return m

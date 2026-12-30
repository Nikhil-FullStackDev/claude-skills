"""Geometry. Working space "P": 1 unit = 1 px of the reference sheet. X=char's left(+), Y=back(+), Z=up."""
import bpy, numpy as np, openvdb, math
S=1.8/786; X0=190.5; Y0=424; Z0=832
row=lambda r: Z0-np.asarray(r,float)
fx=lambda p: np.asarray(p,float)-X0
sy=lambda p: Y0-np.asarray(p,float)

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

# ---------------- SHIRT
TR=np.array([ # row, xl, xr, side_back, side_front
[149,169,212,401,425],[153,161,220,398,433],[157,153,228,396,438],[163,140,241,393,443],[169,126,255,390,447],[175,117,264,388,450],
[181,112,269,385,453],[193,113,268,382,460],[205,117,264,380,465],[217,123,258,380,469],[229,128,253,381,471],[241,131,250,383,472],
[253,132.5,248.5,386,473],[265,132.5,249,388,475],[277,134,248.5,390,476],[289,136,247,392,477],[301,137,247,394,478],[313,135.5,248,396,479],
[325,136,248.5,397,480],[333,133,252,397,481],[341,129,255,397,482],[349,128,256,397,484],[361,126,257.5,398,485],[373,123,261,396,487],[385,121,263.5,397,487],[389,121,264,397,487]],float)
def torso(g,off=0,rows=TR):
    r=rows; return loft(g,r[:,0],fx(r[:,1])-off,fx(r[:,2])+off,sy(r[:,4])-off,sy(r[:,3])+off,p=2.35,sm=6)
def sleeve(g,sgn,off=0,cut=0):
    B=np.array([fx(106.),sy(412.),row(258.)]); ax=np.array([-.325,0,-.945]); 
    x=g.x*sgn; px,py,pz=x-B[0],g.y-B[1],g.z-B[2]
    t=px*ax[0]+pz*ax[2]                      # 0 at hem, negative upward
    u=px*ax[2]*-1+pz*ax[0]                   # across
    tt=np.minimum(t+63,0)
    d=(np.sqrt((u/24.6)**2+(py/25.8)**2+(tt/25.)**2)-1)*25-off
    return d,t
def build_shirt(h=1.05):
    g=Grid((-114,-68,row(396)),(114,50,row(140)),h)
    d=torso(g)
    for s in(1,-1):
        sl,t=sleeve(g,s); sl=smax(sl,t,1.5); d=smin(d,sl,5)
    # hollow hem and sleeve ends
    inner=np.maximum(torso(g,-3.4),g.z-row(381)); d=smax(d,-inner,2)
    for s in(1,-1):
        i,t=sleeve(g,s,-3); d=smax(d,-np.maximum(i,-t-9),1.8)
    # neck opening: tilted ellipse
    c=np.array([0,sy(424.),row(160.)]); a=math.radians(26)
    v=(g.y-c[1])*math.cos(a)+(g.z-c[2])*math.sin(a)
    def hole(r): return (np.sqrt((g.x/(26.+r))**2+(v/(24.5+r))**2)-1)*24
    band=np.maximum(torso(g,1.0),hole(7.0)); d=smin(d,smax(band,-(g.z-row(182)),1),.8)
    axis=-(g.y-c[1])*math.sin(a)+(g.z-c[2])*math.cos(a); d=smax(d,-np.maximum(hole(0),-14-axis),2.4)   # stop the cut before it reaches the back
    return to_mesh('Shirt',g,d,8)
# ---------------- PANTS
from rowdata import front_leg, side_leg
def build_pants(h=1.1):
    g=Grid((-120,-75,row(812)),(124,60,row(374)),h)
    pr=[372,385,397,409,421,433,440,446,470]; pl=[124,122.5,121,118,116,114,113,112,111.5]; pq=[260,262,263,266,267,269,270.5,271.5,272]
    sb=[398,397,396,394,394.5,397.5,399,398.5,398];sf=[480,481,483,483,482,480,479.5,479,478]
    d=loft(g,pr,fx(pl),fx(pq),sy(sf),sy(sb),p=2.3,sm=6)
    rs,l1,r1,l2,r2=front_leg(); rb,b0,b1=side_leg()
    B=np.interp(rs,rb,b0);F=np.interp(rs,rb,b1)-3*np.clip((rs-450)/40,0,1)
    legs=None;inn=None
    for a,b in((l1,r1),(l2,r2)):
        q=loft(g,rs,fx(a),fx(b),sy(F),sy(B),p=2.25,sm=2.5); legs=q if legs is None else smin(legs,q,3)
        i=loft(g,rs,fx(a)+4.5,fx(b)-4.5,sy(F)+4.5,sy(B)-4.5,p=2.25,sm=2.5,cap=False); inn=i if inn is None else np.minimum(inn,i)
    w=np.clip((row(434)-g.z)/20,0,1);w=w*w*(3-2*w); d=d*(1-w)+legs*w; d=smax(d,-np.maximum(inn,g.z-row(796)),2)
    return to_mesh('Pants',g,d,10)
# ---------------- ARMS + FISTS
AR=np.array([[232,95,125,394,430],[245,93,125,394,430],[265,92,127,394,430],[277,91.5,122,395,429],[289,90,117.5,396,427],[301,85.5,115.5,396,428.5],[313,81.5,115,398,431.5],[325,79.5,113,401.5,434],[337,78.2,110.5,405,435],
[349,78,106,409,436.5],[361,77.8,101,412.5,437],[373,77,97,417,439],[385,76,94,420,441.5],[397,73.5,92,422.5,444],[404,73,91,423,446]],float)
def build_arm(sgn,h=.62):
    g=Grid((-124,-36,row(458)),(-58,34,row(228)),h) 
    r=AR; d=loft(g,r[:,0],fx(r[:,1]),fx(r[:,2]),sy(r[:,4]),sy(r[:,3]),p=2.1,sm=7,cap=False); d=np.maximum(smax(d,row(412)-g.z,5),g.z-row(230))
    P=lambda f,s,rw:(fx(f),sy(s),row(rw))
    # fist: metacarpals fan out from the wrist, each finger is three phalanges rolled into a spiral, thumb hangs on the inside
    hand=None
    for s_,k,ln in((446.6,433.5,1.0),(439.2,434.3,1.05),(431.8,433.5,1.0),(425.4,430.8,.9)):
        m=cone(g,P(82.5,432.5+(s_-436)*.55,407),P(79.6,s_,k-1.5),5.6,5.0); hand=m if hand is None else smin(hand,m,2.6)
    palm=smin(cone(g,P(87,439,410),P(90,443,427),6.2,5.6),cone(g,P(86.5,428.5,413),P(88,427,430),5.8,5.6),4); palm=smin(palm,cone(g,P(87,441,430),P(87,427,430),5.2,5.0),3); palm=smin(palm,cone(g,P(89.5,445.5,440),P(89.5,427,438),4.6,4.4),2)   # fills the spiral so only a shallow dimple is left
    d=smin(d,smin(hand,palm,3),5)
    for i,(s_,k,ln) in enumerate(((446.6,433.5,1.0),(439.2,434.3,1.05),(431.8,433.5,1.0),(425.4,430.8,.9))):
        A=P(79.4,s_,k); B=P(88.2,s_*.97+436*.03,k+14.6*ln); C=P(96.6,s_*.95+436*.05,k+8*ln); E=P(91.6,s_*.95+436*.05,k+1.5)
        f=cone(g,A,B,4.9,4.5); f=smin(f,cone(g,B,C,4.4,4.0),.8); f=smin(f,cone(g,C,E,3.9,3.4),.6); d=smin(d,f,.7)
        d=smin(d,np.sqrt((g.x-A[0]+1)**2+(g.y-A[1])**2+(g.z-A[2]+.5)**2)-4.5,.8)          # knuckle
    th=cone(g,P(89,441,409),P(97,446.5,424),5.6,5.2); th=smin(th,cone(g,P(97,446.5,424),P(100.2,450,436),4.9,4.2),1.5); th=smin(th,cone(g,P(100.2,450,436),P(98.6,452,446),4.2,3.4),1.0)
    d=smin(d,th,1.6)
    ob=to_mesh('Arm_R' if sgn>0 else 'Arm_L',g,d,4)
    if sgn<0:
        ob.data.transform(__import__('mathutils').Matrix.Scale(-1,4,(1,0,0))); ob.data.flip_normals()
    return ob
# ---------------- HEAD  (table in 4x crop px: row=30+Y/4, side=120+X/4, halfwidth/4)
HD=np.array([[84,1262,1210,8],[88,1290,1185,30],[96,1312,1155,55],[110,1332,1125,76],[130,1349,1103,92],[170,1369,1085,108],[210,1378,1078,113],[250,1380,1080,113.5],[280,1379,1092,112],[305,1373,1112,110],
[330,1371,1132,106.5],[350,1371,1150,102],[365,1371,1163,97],[380,1370,1180,89],[395,1369,1200,80],[410,1366,1222,69],[425,1363,1246,55],[438,1362,1268,41],[449,1360,1288,27.5],[457,1354,1305,16],[463,1345,1318,8]],float)
def head_front(z): return sy(120+interp(z,row(30+HD[:,0]/4),HD[:,1],1)/4)
def build_head(h=.5):
    g=Grid((-34,-56,row(149)),(34,42,row(48)),h)
    Y=(Z0-g.z-30)*4; X=np.abs(g.x)*4
    ga=lambda v,c,s: np.exp(-((v-c)/s)**2)
    nose=np.interp(Y,[285,300,318,335,347,353,358,364,372,380],[0,3,9,20,31,35,33,24,10,0]); nose=nose*np.exp(-(X/np.interp(Y,[290,320,352,372],[9,9,13,15]))**2)
    nose=nose+7*ga(Y,357,9)*ga(X,14,8)                 # wings
    brow=4*ga(Y,284,13)*ga(X,45,40)-7*ga(Y,306,16)*ga(X,54,27)+4*ga(Y,345,24)*ga(X,62,26)
    lips=4.5*ga(Y,391,7)*ga(X,0,26)+4.5*ga(Y,409,7)*ga(X,0,22)-3*ga(Y,400.5,3.2)*ga(X,0,34)-3*ga(Y,422,7)*ga(X,0,25)+4*ga(Y,444,11)*ga(X,0,22)
    front=np.clip(-(g.y-sy(420.))/12,0,1); off=(nose+brow+lips)/4*front
    class G2: pass
    q=G2(); q.x=g.x;q.y=g.y+off;q.z=g.z
    R=30+HD[:,0]/4; cy=np.interp(HD[:,0],[84,200,300,380,440,463],[1235,1225,1235,1240,1285,1320])
    d=loft(q,R,-HD[:,3]/4,HD[:,3]/4,sy(120+HD[:,1]/4),sy(120+HD[:,2]/4),p=2.12,sm=2.2,cy=sy(120+cy/4))
    return to_mesh('Head',g,d,8)
def build_ear(sgn,h=.32):
    c=np.array([-31.0,sy(120+1192/4),row(30+309/4)]); g=Grid(c-[8,14,17],c+[8,14,17],h)
    # local frame: ear plane flares outward toward the back, leans back at the top
    a=math.radians(28);b=math.radians(13)
    x,y,z=g.x-c[0],g.y-c[1],g.z-c[2]
    tl=math.radians(8); x=x+z*math.tan(tl)
    n=-x*math.cos(a)-y*math.sin(a); u=-x*math.sin(a)*-1*-1+y*math.cos(a); u,w=u*math.cos(b)-z*math.sin(b),u*math.sin(b)+z*math.cos(b)
    # outline: egg, wide on top, narrowing into the lobe
    wd=np.interp(w,[-13,-9,-3,4,10,13],[3.2,4.6,6.6,8.2,7.4,4.5]); cu=np.interp(w,[-13,-4,13],[-2.6,-.4,.3])
    e=np.sqrt(((u-cu)/wd)**2+(w/12.6)**2)
    body=smax((e-1)*7,np.abs(n-.8*e**2)-1.7,1.2)
    dish=np.sqrt(((u-cu+1.2)/(wd*.66))**2+((w-1.2)/8.8)**2); body=smax(body,-smax((dish-1)*5,-(n-.35),.8),.7)
    ridge=np.sqrt(((np.sqrt(((u+2)/3.6)**2+((w-1.8)/6.2)**2)-1)*3.8)**2+(n-.6)**2)-.8; body=smin(body,ridge,.6)
    ob=to_mesh('Ear_R' if sgn>0 else 'Ear_L',g,body,3)
    if sgn<0: ob.data.transform(__import__('mathutils').Matrix.Scale(-1,4,(1,0,0))); ob.data.flip_normals()
    return ob
def build_neck(h=.8):
    g=Grid((-60,-44,row(196)),(60,48,row(112)),h)
    R=[116,128,136,146,153,158,163,170]; hw=[17,18.5,19.3,19.5,19.8,21.5,26,34]
    F=[436,438,441,441,440,441,443,445]; B=[402,404,406,404.5,402,400,397,392]
    d=loft(g,R,-np.array(hw),np.array(hw),sy(F),sy(B),p=2.1,sm=2)
    chest=np.maximum(np.maximum(torso(g,-3.6),g.z-row(150)),smax(row(178)-g.z,(g.y-sy(404)),2)); d=smin(d,chest,6)
    for s in(1,-1):
        d=smin(d,cone(g,(s*14.5,sy(412),row(126)),(s*4.5,sy(441.5),row(167)),2.6,2.2),3)          # sternomastoid
        d=smin(d,cone(g,(s*4.5,sy(444),row(169)),(s*40,sy(424),row(163)),1.8,1.6),2.5)          # clavicle
    return to_mesh('Neck',g,d,5)
# ---------------- SHOES (local u=length, v=side, w=up)
SW=lambda u: np.interp(u,[0,1,3,7,14,30,45,58,72,84,94,101,106,109,110],[0,5,9,13,15.2,15.4,15.2,16.5,18.8,19.2,17.4,14,9.6,5,0])
UH=lambda u: np.interp(u,[0,3,8,20,32,40,48,56,64,72,80,90,98,104,108,110],[40,43,43,39,42,46,45,41,36.5,32.5,29.3,27.2,25,22,17.5,13.5])
class LG:
    def __init__(s,lo,hi,h): g=Grid(lo,hi,h); s.__dict__.update(g.__dict__)
def shoe_xform(ob,sgn):
    from mathutils import Matrix
    th=math.radians(20); V=np.empty(len(ob.data.vertices)*3); ob.data.vertices.foreach_get('co',V); V=V.reshape(-1,3)/S
    u,v,w=(V[:,0]-55)*1.08,V[:,1]*1.12,V[:,2]
    # heel->toe goes to -Y, toes turned out
    x=-(math.sin(th)*u)*1 + math.cos(th)*v ; y=-(math.cos(th)*u) - math.sin(th)*v
    cx=fx(91.5) ; x=x+cx; x=x*sgn; y=y+sy(431)
    P=np.stack([x,y,w],1)*S; ob.data.vertices.foreach_set('co',P.ravel()); 
    ob.data.update()
    import bmesh; bm=bmesh.new();bm.from_mesh(ob.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(ob.data);bm.free()
def keep_uv(ob,f):  # planar uv from local coords before the transform
    me=ob.data; V=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',V); V=V.reshape(-1,3)/S
    li=np.empty(len(me.loops),int); me.loops.foreach_get('vertex_index',li); uv=me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv',f(V)[li].ravel())
def surf_top(u,v):
    w=np.maximum(SW(u)-1.2,.5); H=UH(u); return 12+(H-12)*(1-np.clip(np.abs(v)/w,0,.999)**2.5)**.62
def build_shoe(sgn):
    n='R' if sgn>0 else 'L'; out=[]
    su=smooth1
    def sw(u): 
        f=np.linspace(-6,116,489); return np.interp(u,f,smooth1(SW(f),6))
    def uh(u): 
        f=np.linspace(-6,116,489); return np.interp(u,f,smooth1(UH(f),10))
    g=Grid((-5,-23,-3),(115,23,18),.6); u,v,w=g.x,g.y,g.z
    W=sw(u); d=(np.sqrt((v/np.maximum(W,.4))**2)-1)*np.minimum(W,12); 
    ends=np.maximum(-u,u-110); d=smax(d,ends,2)
    top=np.interp(u,[0,25,60,100,110],[14.5,13.2,12,12,13.2]); bot=np.interp(u,[0,4,88,110],[.8,0,0,2.6])
    d=smax(smax(d,w-top,1.6),bot-w,1.8); groove=np.sqrt((w-(top-3.4))**2+(np.abs(v)-W-.1)**2)-.55; d=smax(d,-groove,.4)
    s=to_mesh('Sole_'+n,g,d,2); keep_uv(s,lambda V:np.stack([V[:,0]/110,V[:,2]/16],1)); out.append(s)
    g=Grid((-5,-23,8),(115,23,52),.6);u,v,w=g.x,g.y,g.z
    W=np.maximum(sw(u)-1.1,.4);H=uh(u); k=np.clip((w-11)/np.maximum(H-11,1),0,1.4)
    # ankle stays upright, toe box domes over
    q=np.interp(u,[0,30,55,75,110],[4.5,4.5,3.2,2.5,2.2]); taper=1-np.interp(u,[0,30,60,110],[.22,.25,.3,.12])*np.clip(k,0,1)
    n2=((np.abs(v)/(W*taper))**2.4+k**q)**(1/2.4); d=(n2-1)*np.minimum(W,10); d=smax(d,np.maximum(1.4+.10*(w-11)-u,u-108.6),3); d=smax(d,10-w,.5)
    # collar opening
    col=(np.sqrt(((u-22)/16)**2+(v/9.5)**2)-1)*9; d=smax(d,-np.maximum(col,26-w),1.5)
    up=to_mesh('Upper_'+n,g,d,3); keep_uv(up,lambda V:np.stack([V[:,0]/110,(V[:,2]-8)/44],1)); 
    # laces ride the upper surface: raycast down onto it
    from mathutils.bvhtree import BVHTree; from mathutils import Vector
    bv=BVHTree.FromPolygons([x.co/S for x in up.data.vertices],[p.vertices for p in up.data.polygons])
    def drop(a,b,l):
        h=bv.ray_cast(Vector((a,b,80)),Vector((0,0,-1)))[0]; return (a,b,(h.z if h else 12)+l)
    V=[];F=[]
    def tube(P,r,seg=8,flat=.6):
        P=crom(P,18); base=len(V)
        for i,p in enumerate(P):
            t=P[min(i+1,len(P)-1)]-P[max(i-1,0)]; t/=np.linalg.norm(t); sd=np.cross(t,[0,0,1]); sd/=np.linalg.norm(sd)+1e-9; up_=np.cross(sd,t)
            rr=r*(1 if 0<i<len(P)-1 else .5)
            for j in range(seg): a=2*math.pi*j/seg; V.append(p+sd*math.cos(a)*rr+up_*math.sin(a)*rr*flat)
        for i in range(len(P)-1):
            for j in range(seg): F.append((base+i*seg+j,base+i*seg+(j+1)%seg,base+(i+1)*seg+(j+1)%seg,base+(i+1)*seg+j))
        F.append(tuple(base+j for j in range(seg))); F.append(tuple(base+(len(P)-1)*seg+j for j in range(seg))[::-1])
    us=[53,59.5,66,72.5,78.5]
    for i,a in enumerate(us):
        hw=9.2-.25*i; tube([drop(a,b,.75+.5*(abs(b)<5)) for b in np.linspace(-hw,hw,7)],1.2)
        if i<len(us)-1:
            for q_ in(1,-1): tube([drop(a+(us[i+1]-a)*t,q_*hw*(1-2*t),1.7) for t in np.linspace(0,1,5)],.8)
    la=poly_mesh('Laces_'+n,V,F)
    # dark tongue bed under the laces + stitched toe-cap line are drawn on a slightly raised patch
    gu,gv=np.linspace(47,83,30),np.linspace(-1,1,15); PV=[drop(a,b*(6.8-1.6*max(0,(a-77)/6)**2),.28) for a in gu for b in gv]
    PF=[(i*15+j,i*15+j+1,(i+1)*15+j+1,(i+1)*15+j) for i in range(29) for j in range(14)]
    bed=poly_mesh('Bed_'+n,PV,PF)
    out+= [up,la,bed]
    for o in out: shoe_xform(o,sgn)
    for p in [0]:
        me=bed.data
        if sum(f.normal.z for f in me.polygons)<0: me.flip_normals()
    return out

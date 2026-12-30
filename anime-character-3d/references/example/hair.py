import numpy as np, math
from build_geo import *
# --- shell the locks lie on
YC=sy(432.);ZC=float(row(82));A,Bf,Bb,H=39.5,44.5,43.,38.
def taper(z): return np.interp(832-z,[90,100,112,124,134],[1,.95,.83,.68,.58])
def rad(z,isback):
    e=math.sqrt(max(0.,1-(max(0,z-ZC)/H)**2)); r=832-z
    side=np.interp(r,[84,92,100,110,124,134],[1,.94,.83,.73,.62,.5]); 
    return max(A*e*side,.01), max((Bb*e*float(taper(z)) if isback else Bf*e*np.interp(r,[90,130],[1,.95])),.01)
def Nf(X,Y): nx=800+X/10.;ny=40+Y/10.; return (nx-875.75)*.678, 832-(145.5+(ny-202)*.678)          # front view -> x,z
def Ns(X,Y): return Y0-(370+X/12.), 832-(35+Y/12.)                                                   # side view -> y,z
def Nb(X,Y): return -(X-620)/5., 832-(30+Y/5.)
def lift(view,X,Y,push=0,off=0):
    if view in'fb':
        x,z=(Nf if view=='f' else Nb)(X,Y); b=view=='b'; a,d=rad(z,b); a+=push;d+=push; q=max(0,1-(x/a)**2); y=YC+(1 if b else -1)*d*math.sqrt(q)+off
    else:
        y,z=Ns(X,Y); b=y>YC; a,d=rad(z,b); a+=push;d+=push; q=max(0,1-((y-YC)/d)**2); x=a*math.sqrt(q)
        if view=='m': x=min(x,abs(off))*(1 if off>=0 else -1)
        elif view=='l': x=-x
    return np.array([x,y,z])
NT,NR=26,12
def lock(V,F,UV,P,wid,var,thick=.34,root=.32,peak=.4):
    P=crom(P,NT); base=len(V); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]
    C=np.array([0,YC,ZC-8]); sidep=None
    for i in range(NT):
        t=i/(NT-1); n=P[i]-C; n[2]=max(n[2],0); n/=np.linalg.norm(n)+1e-9
        s=np.cross(T[i],n); L=np.linalg.norm(s); s=s/L if (L>.15 or sidep is None) else sidep
        if sidep is not None:
            if s@sidep<0: s=-s
            s=.5*s+.5*sidep; s/=np.linalg.norm(s)
        sidep=s; n=np.cross(s,T[i]); n/=np.linalg.norm(n); n=n if n@(P[i]-C)>0 else -n
        w=root+(1-root)*math.sin(min(t/peak,1)*math.pi/2) if t<peak else (1-((t-peak)/(1-peak))**1.75)
        w=max(w,.015)*wid/2; h=min(w*thick,2.6)
        for j in range(NR):
            a=2*math.pi*j/NR; c,si=math.cos(a),math.sin(a)
            ridge=h*(si if si>0 else si*.6)*(1-.25*abs(c)); bend=-.10*w*c*c   # lens section curling round the head
            V.append(P[i]+s*c*w+n*(ridge+bend))
    for i in range(NT-1):
        for j in range(NR):
            F.append((base+i*NR+j,base+i*NR+(j+1)%NR,base+(i+1)*NR+(j+1)%NR,base+(i+1)*NR+j))
            cu=lambda k:(.5-.5*math.cos(2*math.pi*k/NR))
            top=j<NR/2
            UV.append([((var+.04+.92*(cu(k) if top else .02))/8,1-q/(NT-1)) for k,q in((j,i),(j+1,i),(j+1,i+1),(j,i+1))])
    F.append(tuple(base+j for j in range(NR))[::-1]); UV.append([((var+.03)/8,.99)]*NR)
    F.append(tuple(base+(NT-1)*NR+j for j in range(NR))); UV.append([((var+.03)/8,.01)]*NR)
FR=[ # front fringe: pts(e_hair px), width, push, variant (0-3 highlight, 4-7 plain)
([(925,370),(800,520),(735,800),(706,1110)],250,2.6,0),([(945,400),(945,600),(895,820),(812,1035)],150,3.6,1),([(900,360),(700,480),(640,720),(606,1010)],130,1.8,4),
([(870,340),(630,470),(500,700),(436,995)],225,2.4,2),([(840,320),(520,470),(370,720),(372,1130)],190,1.4,5),([(800,290),(400,450),(270,740),(285,1040)],180,.8,6),
([(955,385),(1050,440),(1130,680),(1086,1000)],175,2.6,3),([(965,380),(1130,440),(1215,700),(1130,1165)],190,1.8,1),([(975,370),(1230,500),(1310,760),(1275,1040)],180,.9,6),
([(960,420),(985,520),(1040,640),(1040,790)],90,2.0,5),([(700,560),(610,680),(560,800),(505,930)],110,3.2,4),([(1120,560),(1185,700),(1190,850),(1160,1010)],100,3.0,5)]
SIL=[([(930,260),(860,150),(730,85),(585,92)],120,2,0,2),([(920,300),(680,185),(420,195),(262,275)],150,1.5,-3,4),([(880,320),(520,260),(260,390),(115,465)],170,1.5,-5,5),
([(700,330),(350,400),(165,570),(48,632)],170,1.2,-6,4),([(500,420),(230,580),(135,745),(44,835)],160,1,-7,6),([(350,560),(200,780),(145,990)],150,.8,-3,7),
([(930,290),(640,190),(350,260),(190,350)],150,1,9,5),([(700,330),(330,380),(170,520),(95,560)],160,1,10,6),([(480,420),(210,600),(120,740),(80,790)],150,.8,12,7),
([(955,240),(1050,165),(1180,220),(1295,350)],130,1.5,-3,3),([(970,260),(1200,290),(1350,480),(1455,612)],170,1.5,-5,4),([(1100,340),(1310,520),(1370,730),(1460,832)],165,1.2,-6,5),([(1230,560),(1330,800),(1372,1000)],140,.8,-3,7),
([(970,260),(1180,250),(1320,400),(1390,480)],150,1,9,5),([(1100,330),(1320,520),(1385,660),(1430,720)],150,1,11,6)]
SD=[([(700,230),(730,430),(775,680),(752,930)],185,1.6,6),([(820,230),(880,450),(870,690),(815,865)],150,2.0,5),([(920,210),(990,430),(970,610),(912,770)],160,2.4,4),
([(600,200),(560,420),(600,520),(630,690)],200,1.0,7),([(560,190),(470,430),(520,590),(420,745)],230,1.5,5),([(480,190),(340,350),(260,520),(138,718)],190,1.6,4),([(520,190),(420,380),(400,560),(330,760)],210,1.2,6),
([(420,300),(270,540),(208,848)],170,1,7),([(430,520),(310,720),(312,950)],190,.4,7),([(500,560),(410,840),(402,1140)],180,.4,7),([(580,620),(490,880),(512,1130)],160,.5,7)]
MID=[([(560,190),(680,115),(860,125),(1022,120)],130,2,(-7,),2),([(640,180),(850,150),(1080,230),(1238,282)],150,.5,(-12,9),4),([(540,190),(400,190),(300,270),(242,352)],150,1.5,(-9,10),5),([(480,200),(330,270),(230,390),(150,472)],160,1.5,(-13,2,15),4),([(400,260),(260,420),(200,600),(136,715)],160,1.2,(-8,8),6)]
BK=[([(x0,240),((x0*.5+x1*.5),400),(x1,y1)],w,.3,7) for x0,x1,y1,w in((470,520,500,95),(530,547,532,85),(572,582,518,80),(618,612,538,88),(655,650,520,80),(700,680,532,85),(765,712,512,95))]+[
([(540,190),(500,300),(512,405)],110,1.0,6),([(695,190),(738,300),(727,402)],110,1.0,6),([(570,180),(535,320),(548,455)],125,1.3,5),([(670,170),(705,310),(680,462)],130,1.4,4),([(625,170),(632,330),(612,470)],120,1.1,7),
([(590,105),(505,190),(468,330)],130,2.0,5),([(640,105),(735,200),(770,325)],130,2.0,4),([(600,100),(545,210),(525,370)],125,2.6,4),([(628,100),(690,210),(712,365)],125,2.7,5),([(613,100),(622,220),(612,392)],135,3.1,2)]
def lay(p,i,n): t=i/(n-1); return p*(.35+.65*min(1,t*2))+1.3*t*t
def build_hair():
    V,F,UV=[],[],[]; k1=.0678
    for P,w,p,v in FR: lock(V,F,UV,[lift('f',x,y,lay(p,i,len(P))) for i,(x,y) in enumerate(P)],w*k1,v)
    for P,w,p,o,v in SIL:
        n=len(P); lock(V,F,UV,[lift('f',x,y,lay(p,i,n),o*i/(n-1)) for i,(x,y) in enumerate(P)],w*k1*1.12,v,peak=.58)
    for P,w,p,v in SD:
        for vw in'sl': lock(V,F,UV,[lift(vw,x,y,lay(p,i,len(P))) for i,(x,y) in enumerate(P)],w/12,v)
    for P,w,p,xs,v in MID:
        for x0 in xs:
            n=len(P); lock(V,F,UV,[lift('m',x,y,lay(p,i,n),x0*(.35+.65*i/(n-1))) for i,(x,y) in enumerate(P)],w/12,v)
    for P,w,p,v in BK: lock(V,F,UV,[lift('b',x,y,lay(p,i,len(P))) for i,(x,y) in enumerate(P)],w/5,v)
    for pts,w in((((555,185),(560,140),(610,100),(700,78)),2.6),(((550,190),(530,160),(505,135),(478,115)),2.2)):   # cowlicks
        lock(V,F,UV,[np.array([(-2+i*1.2)*(1 if w>2.4 else -1),*Ns(x,y)]) for i,(x,y) in enumerate(pts)],w,7,.6)
    b0=len(V); nu,nv=72,16; zb=float(row(80)); zt=ZC+H*.985             # solid crown: fills gaps between lock roots
    for j in range(nv):
        z=zb+(zt-zb)*math.sin(j/(nv-1)*math.pi/2)
        for i in range(nu): th=2*math.pi*i/nu; a,d=rad(z,math.cos(th)>0); V.append((a*.985*math.sin(th),YC+d*.985*math.cos(th),z))
    for j in range(nv-1):
        for i in range(nu): F.append((b0+j*nu+i,b0+j*nu+(i+1)%nu,b0+(j+1)*nu+(i+1)%nu,b0+(j+1)*nu+i)); UV.append([(0,0)]*4)
    F.append(tuple(b0+i for i in range(nu))[::-1]); UV.append([(0,0)]*nu); F.append(tuple(b0+(nv-1)*nu+i for i in range(nu))); UV.append([(0,0)]*nu)
    h=poly_mesh('Hair',V,F); uv=h.data.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv',np.array([c for f in UV for c in f],float).ravel())
    # fuse the locks: roots buried in their neighbours vanish, tips stay
    import bmesh as _b; bm=_b.new();bm.from_mesh(h.data);_b.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(h.data);bm.free()
    bpy.context.view_layer.objects.active=h; m=h.modifiers.new('v','REMESH');m.mode='VOXEL';m.voxel_size=.19*S;m.use_smooth_shade=True; bpy.ops.object.modifier_apply(modifier='v')
    m=h.modifiers.new('s','SMOOTH');m.factor=.5;m.iterations=7; bpy.ops.object.modifier_apply(modifier='s')
    CV,CF=[],[]; na,nz=180,30                            # inner cap so no scalp shows between locks
    for i in range(na):
        th=2*math.pi*i/na
        deg=abs(((math.degrees(th)+180)%360)-180)          # 0 back .. 180 front
        lowrow=np.interp(deg,[0,40,52,62,74,84,110,125,137,160,180],[131,128,113,94,96,101,101,97,91,85,84.5]); zl=832-lowrow-(0 if deg<66 or deg>140 else 8*(1-abs((deg%11)/5.5-1))-4)
        for j in range(nz):
            z=zl+(ZC+H*.93-zl)*math.sin(j/(nz-1)*math.pi/2); a,d=rad(z if z<ZC else ZC+(z-ZC)/.935,math.cos(th)>0)
            s=.925; CV.append((a*s*math.sin(th),YC+d*s*math.cos(th),z))
    for i in range(na):
        for j in range(nz-1): a=i*nz+j;b=((i+1)%na)*nz+j; CF.append((b,a,a+1,b+1))
    cap=poly_mesh('HairCap',CV,CF); u=cap.data.uv_layers.new(name='UVMap'); u.data.foreach_set('uv',np.full(len(cap.data.loops)*2,.985))
    import bmesh
    bm=bmesh.new();bm.from_mesh(h.data);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(h.data);bm.free()
    if sum((f.normal.dot(f.center-__import__('mathutils').Vector((0,YC*S,(ZC-5)*S)))) for f in cap.data.polygons)<0: cap.data.flip_normals()
    return h,cap

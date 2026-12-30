"""blender -b --factory-startup --python build_character.py -- WORKDIR     (WORKDIR holds resolved.json from prep.py)
Writes WORKDIR/model.blend and WORKDIR/export.json."""
import sys, os, json, math; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh, numpy as np; bpy.ops.wm.read_factory_settings(use_empty=True)
import sdfkit as k; from sdfkit import Grid, loft, cone, smin, smax, to_mesh, crom, outline
W=os.path.abspath(sys.argv[-1]); R=json.load(open(W+'/resolved.json')); k.configure(R['height_m'],R['height_px'],0,0,0); S=k.S; H=R['height_px']; D=bpy.data.objects
def field(g,s,flip,off=0,cap=True):
    f=-1 if flip else 1; t=s['type']
    if s.get('yaw'):                               # turn the shape about its own vertical axis (feet pointing outward)
        class Q: pass
        a=-math.radians(s['yaw'])*f; cx,cy=s['pivot'][0]*f,s['pivot'][1]; q=Q(); q.x=cx+(g.x-cx)*math.cos(a)+(g.y-cy)*math.sin(a); q.y=cy-(g.x-cx)*math.sin(a)+(g.y-cy)*math.cos(a); q.z=g.z; g=q
    if t=='plane':                                 # everything above a plane that drops toward the front
        c=s['P']; a=math.radians(s.get('tilt',0)); return -((g.z-c[2])*math.cos(a)-(g.y-c[1])*math.sin(a))
    if t=='loft':
        T=np.array(s['T']); x=np.sort(T[:,1:3]*f,1); return loft(g,-T[:,0],x[:,0]+off,x[:,1]-off,T[:,3]+off,T[:,4]-off,p=s.get('p',2.3),sm=s.get('sm',2),cap=cap)
    if t=='limb':
        d=None; P=s['P']
        for a,b in zip(P,P[1:]): c=cone(g,(a[0]*f,a[1],a[2]),(b[0]*f,b[1],b[2]),a[3]-off,b[3]-off); d=c if d is None else smin(d,c,s.get('joint',1.5))
        return d
    c=s['P']; r=s['radii']; return (np.sqrt(((g.x-c[0]*f)/r[0])**2+((g.y-c[1])/r[1])**2+((g.z-c[2])/r[2])**2)-1)*min(r)
def bounds(s):
    lo,hi=map(np.array,bounds0(s))
    if s.get('yaw'): c=np.array(s['pivot']); r=np.hypot(*(np.maximum(hi[:2]-c,c-lo[:2]))); lo[:2]=c-r; hi[:2]=c+r
    return lo,hi
def bounds0(s):
    if s['type']=='loft': T=np.array(s['T']); return [T[:,1].min(),T[:,3].min(),T[:,0].min()],[T[:,2].max(),T[:,4].max(),T[:,0].max()]
    if s['type']=='limb': P=np.array(s['P']); return (P[:,:3]-P[:,3:]).min(0),(P[:,:3]+P[:,3:]).max(0)
    return np.array(s['P'])-s['radii'],np.array(s['P'])+s['radii']
def solid(p):
    L=[];lo=[];hi=[]
    for s in p['shapes']:
        for fl in((False,True) if s.get('mirror') else (False,)):
            a,b=bounds(s) if s['type']!='plane' else (np.zeros(3),np.zeros(3))
            if fl: a[0],b[0]=-b[0],-a[0]
            L.append((s,fl)); 
            if s.get('op')!='cut': lo.append(a);hi.append(b)
    lo,hi=np.min(lo,0),np.max(hi,0); h=p.get('voxel') or max(.0011*H,(np.prod(hi-lo)/4.5e6)**(1/3)); g=Grid(lo-5*h-2,hi+5*h+2,h); d=None; cuts=[]
    for s,fl in L:
        q=field(g,s,fl)
        if s.get('op')=='cut': cuts.append((q,s.get('blend',2)));continue
        d=q if d is None else smin(d,q,s.get('blend',4)) if s.get('blend',4)>0 else np.minimum(d,q)
        if 'hollow' in s:
            o=s['hollow']; T=np.array(s.get('T',[[0]])); w=max(o.get('wall',3),2.6*h); dp=o.get('depth',18); i=field(g,s,fl,w,False); zl,zh=T[:,0].min(),T[:,0].max(); e=o.get('open','bottom')
            if e in('bottom','both'): cuts.append((np.maximum(i,g.z-zl-dp),1.5))
            if e in('top','both'): cuts.append((np.maximum(i,zh-dp-g.z),1.5))
    for q,b in cuts: d=smax(d,-q,b)
    return to_mesh(p['name'],g,d,p.get('relax',6))
def hair(p):
    c=np.array(p['cap']['c']); A,Bd,Hz=p['cap']['r']; drop=p['cap'].get('drop',0); V=[];F=[]
    def rad(z): e=math.sqrt(max(0.,1-(max(0,z-c[2])/Hz)**2)); return max(A*e,.01),max(Bd*e,.01)
    def lift(v,u,z,push):
        a,d=rad(z); a+=push;d+=push
        if v=='side': y=-u; q=max(0,1-((y-c[1])/d)**2); return np.array([c[0]+a*math.sqrt(q),y,z])
        x=u if v=='front' else -u; q=max(0,1-((x-c[0])/a)**2); return np.array([x,c[1]+(1 if v=='back' else -1)*d*math.sqrt(q),z])
    def lock(P,wid,thick,peak,sharp=1.75):
        P=crom(P,28); NR=12; b=len(V); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]+1e-9; C=c-[0,0,Hz*.2]; sp=None
        for i in range(28):
            t=i/27; n=P[i]-C; n[2]=max(n[2],0); n/=np.linalg.norm(n)+1e-9; s=np.cross(T[i],n); L=np.linalg.norm(s); s=s/L if (L>.15 or sp is None) else sp
            if sp is not None: s=-s if s@sp<0 else s; s=.5*s+.5*sp; s/=np.linalg.norm(s)+1e-9
            sp=s; n=np.cross(s,T[i]); n/=np.linalg.norm(n)+1e-9; n=n if n@(P[i]-C)>0 else -n
            w=.35+.65*math.sin(min(t/peak,1)*math.pi/2) if t<peak else 1-((t-peak)/(1-peak))**sharp; w=max(w,.02)*wid/2; h=min(w*thick,wid*max(.2,thick*.45))
            for j in range(NR): a=2*math.pi*j/NR; V.append(P[i]+s*math.cos(a)*w+n*(h*math.sin(a)*(1 if math.sin(a)>0 else .6)-.1*w*math.cos(a)**2))
        for i in range(27):
            for j in range(NR): F.append((b+i*NR+j,b+i*NR+(j+1)%NR,b+(i+1)*NR+(j+1)%NR,b+(i+1)*NR+j))
        F.append(tuple(b+j for j in range(NR))[::-1]); F.append(tuple(b+27*NR+j for j in range(NR)))
    for L in p.get('locks',[]):
        n=len(L['P']); pu=L.get('push',1.5); Q=[lift(L['view'],u,z,L['root'] if (i==0 and 'root' in L) else pu*(.4+.6*min(1,2*i/(n-1)))) for i,(u,z) in enumerate(L['P'])]
        for q in L.get('offset',[0]): lock([x+[0,q,0] if L['view']!='side' else x+[q,0,0] for x in Q],L['width'],L.get('thick',.36),L.get('peak',.45),L.get('sharp',1.75))
        if L.get('mirror') or (L['view']=='side' and not L.get('single')): lock([[2*c[0]-x[0],x[1],x[2]] for x in map(np.array,Q)],L['width'],L.get('thick',.36),L.get('peak',.45),L.get('sharp',1.75))
    b=len(V); nu,nv=72,20; zb=c[2]-drop; zt=c[2]+Hz*.985
    for j in range(nv):
        z=zb+(zt-zb)*math.sin(j/(nv-1)*math.pi/2); a,d=rad(z)
        for i in range(nu): t=2*math.pi*i/nu; V.append((c[0]+a*.97*math.sin(t),c[1]+d*.97*math.cos(t),z))
    for j in range(nv-1):
        for i in range(nu): F.append((b+j*nu+i,b+j*nu+(i+1)%nu,b+(j+1)*nu+(i+1)%nu,b+(j+1)*nu+i))
    F.append(tuple(b+i for i in range(nu))[::-1]); F.append(tuple(b+(nv-1)*nu+i for i in range(nu)))
    if p.get('shapes'):                            # solid masses such as buns, ponytails, long back hair
        o=solid(dict(p,name='tmp')); b=len(V); V.extend([v.co/S for v in o.data.vertices]); F.extend([tuple(b+i for i in q.vertices) for q in o.data.polygons]); D.remove(o)
    ob=k.poly_mesh(p['name'],V,F); bm=bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); bm.to_mesh(ob.data); bm.free(); bpy.context.view_layer.objects.active=ob
    m=ob.modifiers.new('v','REMESH'); m.mode='VOXEL'; m.voxel_size=p.get('voxel',max(p['cap']['r'])/230)*S; m.use_smooth_shade=True; bpy.ops.object.modifier_apply(modifier='v')
    m=ob.modifiers.new('s','SMOOTH'); m.factor=.5; m.iterations=6; bpy.ops.object.modifier_apply(modifier='s')
    P=np.array([v.co for v in ob.data.vertices])/S; N=np.array([v.vector for v in ob.data.vertex_normals]); q=P-c; q[:,2]=np.maximum(q[:,2],0); q/=np.linalg.norm(q,axis=1)[:,None]+1e-9
    ob.data.attributes.new('hn','FLOAT_VECTOR','POINT').data.foreach_set('vector',(.75*q+.25*N).astype(np.float32).ravel()); return ob
def load(f): return bpy.data.images.load(f if os.path.isabs(f) else W+'/'+f)
def project(name,tex,nattr=None,shape=.10,sym=False,turn=None):
    """Blend the front/back/side drawings by surface normal; emission only."""
    m=bpy.data.materials.new(name); m.use_nodes=True; m.use_backface_culling=True; N,L=m.node_tree.nodes,m.node_tree.links; N.clear()
    def mt(op,a,b=None):
        q=N.new('ShaderNodeMath'); q.operation=op
        for i,v in enumerate((a,b)):
            if v is None: continue
            if isinstance(v,(int,float)): q.inputs[i].default_value=v
            else: L.new(v,q.inputs[i])
        return q.outputs[0]
    ge=N.new('ShaderNodeNewGeometry'); sp=N.new('ShaderNodeSeparateXYZ'); L.new(ge.outputs['Position'],sp.inputs[0]); sn=N.new('ShaderNodeSeparateXYZ')
    if nattr: at=N.new('ShaderNodeAttribute'); at.attribute_name=nattr; L.new(at.outputs['Vector'],sn.inputs[0])
    else: L.new(ge.outputs['Normal'],sn.inputs[0])
    X,Y,Z=(mt('DIVIDE',sp.outputs[i],S) for i in range(3)); nx,ny,nz=sn.outputs; P3=lambda a:mt('POWER',mt('MAXIMUM',a,0.),3.)
    w=dict(front=P3(mt('MULTIPLY',ny,-1.)),back=P3(ny),side=P3(mt('ABSOLUTE',nx))); u=dict(front=X,back=mt('MULTIPLY',X,-1.),side=mt('MULTIPLY',Y,-1.))
    if sym: u['front']=u['back']=mt('MULTIPLY',mt('ABSOLUTE',X),-1.)          # only the image-left one is drawn cleanly: use it twice
    if turn:                                       # feet: the side drawing follows the foot's own direction, not the body's
        a,(cx,cy)=math.radians(turn[0]),turn[1]; ax=mt('MULTIPLY',mt('ABSOLUTE',X),-1.); mx=mt('MULTIPLY',nx,mt('MULTIPLY',mt('SIGN',X),-1.)); cx=-abs(cx)
        u['side']=mt('MULTIPLY',mt('ADD',mt('ADD',mt('MULTIPLY',mt('SUBTRACT',ax,cx),math.sin(a)),mt('MULTIPLY',mt('SUBTRACT',Y,cy),math.cos(a))),cy),-1.)
        ls=mt('ADD',mt('MULTIPLY',mx,math.cos(a)),mt('MULTIPLY',ny,-math.sin(a))); w['side']=mt('MULTIPLY',P3(mt('ABSOLUTE',ls)),3.)
        dx=mt('SUBTRACT',mt('MULTIPLY',mt('SUBTRACT',ax,cx),math.cos(a)),mt('MULTIPLY',mt('SUBTRACT',Y,cy),math.sin(a))); ln=mt('ADD',mt('MULTIPLY',mx,math.sin(a)),mt('MULTIPLY',ny,math.cos(a)))
        for v,q in(('front',-1.),('back',1.)):     # redrawn toe and heel are seen straight along the foot
            if v in turn[2]: u[v]=mt('MULTIPLY',dx,-q); w[v]=mt('MULTIPLY',P3(mt('MULTIPLY',ln,q)),4.)
        if turn[2]:                                # line art: switch pictures sharply, a slow blend shows both
            P9=lambda v:mt('MULTIPLY',mt('POWER',mt('MAXIMUM',v,0.),14.),40.); w['side']=P9(mt('ABSOLUTE',ls))
            for v,q in(('front',-1.),('back',1.)):
                if v in turn[2]: w[v]=P9(mt('MULTIPLY',ln,q*1.08))
    if 'front' not in tex and 'back' not in tex: w['side']=1.0
    if 'back' not in tex and 'front' in tex: w['front']=P3(mt('ABSOLUTE',ny))       # no back drawing: reuse the front
    if 'front' not in tex and 'back' in tex: w['back']=P3(mt('ABSOLUTE',ny))
    acc=tot=None
    for v,t in tex.items():
        c=N.new('ShaderNodeCombineXYZ'); L.new(mt('DIVIDE',mt('SUBTRACT',u[v],t['u'][0]),t['u'][1]-t['u'][0]),c.inputs[0]); L.new(mt('DIVIDE',mt('SUBTRACT',Z,t['z'][0]),t['z'][1]-t['z'][0]),c.inputs[1])
        i=N.new('ShaderNodeTexImage'); i.image=load(t['file']); i.extension='EXTEND'; L.new(c.outputs[0],i.inputs[0]); q=N.new('ShaderNodeVectorMath'); q.operation='SCALE'; L.new(i.outputs[0],q.inputs[0]); ww=mt('ADD',w[v],1e-4); L.new(ww,q.inputs['Scale'])
        if acc is None: acc,tot=q.outputs[0],ww
        else: s=N.new('ShaderNodeVectorMath'); L.new(acc,s.inputs[0]); L.new(q.outputs[0],s.inputs[1]); acc,tot=s.outputs[0],mt('ADD',tot,ww)
    lam=mt('ADD',mt('ADD',mt('MULTIPLY',nx,-.35),mt('MULTIPLY',ny,-.55)),mt('MULTIPLY',nz,.6)); f=mt('ADD',mt('MULTIPLY',lam,shape),1-shape*.35)
    q=N.new('ShaderNodeVectorMath'); q.operation='SCALE'; L.new(acc,q.inputs[0]); L.new(mt('DIVIDE',f,tot),q.inputs['Scale']); e=N.new('ShaderNodeEmission'); L.new(q.outputs[0],e.inputs[0]); o=N.new('ShaderNodeOutputMaterial'); L.new(e.outputs[0],o.inputs[0]); return m
def imgmat(name,f):
    m=bpy.data.materials.new(name); m.use_nodes=True; m.use_backface_culling=True; N,L=m.node_tree.nodes,m.node_tree.links; N.clear(); t=N.new('ShaderNodeTexImage'); t.image=load(f); t.extension='EXTEND'; e=N.new('ShaderNodeEmission'); o=N.new('ShaderNodeOutputMaterial'); L.new(t.outputs[0],e.inputs[0]); L.new(e.outputs[0],o.inputs[0]); return m
def nose(ob,n):                                    # gentle bump; the face itself is drawn
    P=np.array([v.co for v in ob.data.vertices])/S; f=np.clip(-np.array([v.vector for v in ob.data.vertex_normals])[:,1],0,1); t=(P[:,2]-n['z'])/n['height']
    prof=np.where(t<0,np.exp(-(t/.28)**2),np.clip(1-t,0,1)**1.4); P[:,1]-=n['depth']*prof*np.exp(-(P[:,0]/n['width'])**2)*f; ob.data.vertices.foreach_set('co',(P*S).ravel()); ob.data.update()
cfg=dict(faces={},bake={}); names=[]
ONLY=[q for q in os.environ.get('ONLY','').split(',') if q]      # quick tests: ONLY=Shoe,Pants
for p in R['parts']:
    if ONLY and not any(p['name'].startswith(q) for q in ONLY): continue
    ob=hair(p) if 'cap' in p else solid(p)
    if 'nose' in p and p['nose']: nose(ob,p['nose'])
    ob.data.materials.clear()
    if 'face' in p:
        F=p['face']; P=np.array([v.co for v in ob.data.vertices])/S; li=np.empty(len(ob.data.loops),int); ob.data.loops.foreach_get('vertex_index',li)
        uv=np.stack([(P[:,0]-F['u'][0])/(F['u'][1]-F['u'][0]),(P[:,2]-F['z'][0])/(F['z'][1]-F['z'][0])],1); back=P[:,1]>np.median(P[:,1]); uv[back]=.015; ob.data.uv_layers.new(name='UVMap').data.foreach_set('uv',np.clip(uv,.015,.985)[li].ravel())
        for n,f in F['images'].items(): m=imgmat('Face' if n=='neutral' else 'Face_'+n,f); m.use_fake_user=True
        ob.data.materials.append(bpy.data.materials['Face'])
    elif p['tex'] and not p.get('flat'): ob.data.materials.append(project(p['name'],p['tex'],'hn' if 'cap' in p else None,p.get('form',.10),p.get('sym',False),p.get('turn') and [p['turn'],next(s['pivot'] for s in p['shapes'] if 'pivot' in s),list(p.get('drawn',{}))])); cfg['bake'][p['name']]=p.get('bake',2048)
    else: ob.data.materials.append(k.flat_material(p['name'],p['colors'][0]))
    t=p.get('ink',.0009*H)
    if t: outline(ob,t,even='cap' not in p)
    cfg['faces'][p['name']]=p.get('tris',60000 if 'cap' in p else 26000); print('built',p['name'],len(ob.data.vertices),flush=True)
bpy.ops.wm.save_as_mainfile(filepath=W+'/model.blend'); json.dump(cfg,open(W+'/export.json','w'))

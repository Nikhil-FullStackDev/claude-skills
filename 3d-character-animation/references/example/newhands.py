"""blender -b dark_knight_character.blend --python character3/newhands.py -- out.blend rollR rollL : jointed hands (anim/hands.npz), closed to a fist, in place of the sculpted ones"""
import bpy,sys,os,numpy as np; sys.path.insert(0,'anim'); import handpose as H; a=sys.argv[sys.argv.index('--')+1:]; D=bpy.data
z=np.load('anim/work/rig.npz'); g=H.geo(); him=D.images.load(os.path.abspath('anim/hand.png')); him.name='hand.png'; him.pack()
hm=D.materials.new('HandSkin'); hm.use_nodes=True; hm.use_backface_culling=True; N,L=hm.node_tree.nodes,hm.node_tree.links; N.clear(); e=N.new('ShaderNodeEmission'); t=N.new('ShaderNodeTexImage'); t.image=him; q=N.new('ShaderNodeOutputMaterial'); L.new(t.outputs[0],e.inputs[0]); L.new(e.outputs[0],q.inputs[0])
T=H.fk(H.P_('fist')); V1=np.c_[g['V'].astype(float),np.ones(len(g['V']))]; W=g['W']; V0=W[:,-1:]*V1[:,:3]+sum(W[:,k:k+1]*(V1@T[b][0].T)[:,:3] for k,b in enumerate(H.BN))
# a closed fist is full of flesh: a dark core fills the tunnel of the curled fingers, or daylight shows between thumb and index finger
J={b:T[b][0][:3,:3]@g['J'][k].astype(float)+T[b][0][:3,3] for k,b in enumerate(H.BN)}
def core():
    c0,c1=[(J[f+'2']+J[f+'3']+J[f+'1'])/3 for f in 'IP']; ax=(c1-c0)/np.linalg.norm(c1-c0); e1=np.cross(ax,[1,0,0]); e1/=np.linalg.norm(e1); e2=np.cross(ax,e1); n,m=16,9; P=[]; Q=[]
    for k in range(m): t=k/(m-1); r=.0115*np.sqrt(max(1-(2*t-1)**4,.02)); P+=[c0+(c1-c0)*(t*1.0-.0)+r*(e1*np.cos(a_)+e2*np.sin(a_)) for a_ in np.linspace(0,2*np.pi,n,endpoint=False)]
    for k in range(m-1): Q+=[[k*n+q,k*n+(q+1)%n,(k+1)*n+(q+1)%n,(k+1)*n+q] for q in range(n)]
    return np.array(P),Q+[list(range(n))[::-1],[(m-1)*n+q for q in range(n)]]
CV,CF=core()
def ball(c,ax,r):          # web between thumb and index finger
    n,m=14,8; ax=ax/np.linalg.norm(ax); e1=np.cross(ax,[.3,1,0]); e1/=np.linalg.norm(e1); e2=np.cross(ax,e1); B=np.stack([ax*r[0],e1*r[1],e2*r[2]],1); P=[B@[np.cos(t),np.sin(t)*np.cos(q),np.sin(t)*np.sin(q)]+c for t in np.linspace(.12,np.pi-.12,m) for q in np.linspace(0,2*np.pi,n,endpoint=False)]
    return np.array(P),[[k*n+q,k*n+(q+1)%n,(k+1)*n+(q+1)%n,(k+1)*n+q] for k in range(m-1) for q in range(n)]+[list(range(n))[::-1],[(m-1)*n+q for q in range(n)]]
q0=(J['T2']+J['T3'])/2; q1=J['I2']*.35+J['I3']*.65; BV,BF=ball((q0+q1)/2,J['T3']-J['T2'],(.021,.009,.009)); CF=CF+[[q+len(CV) for q in f] for f in BF]; CV=np.r_[CV,BV]; dark=g['UV'].reshape(-1,g['F'].shape[1],2)[int(np.argmin(np.abs(g['V'][g['F'][:,0]]-[.02,0,-.02]).sum(1)))].mean(0)
for i,s in enumerate('RL'):
    o=[D.objects[q] for q in('Hand_R','Hand_L') if (D.objects[q].data.vertices[0].co.x<0)==(s=='R')][0]; nm=o.name; ink=[m for m in o.modifiers if m.type=='SOLIDIFY'][0]; im=o.data.materials[len(o.data.materials)-1]
    A=H.frame(s,z['rW'][i],z['rF'][i]); r=float(a[1+i]); A=A@H.R_((1,0,0),r)[0]; V=z['rW'][i]+H.cuff(V0,s)@A.T; F=g['F'].tolist(); UV=g['UV'].astype(float)
    n0=len(V); V=np.r_[V,z['rW'][i]+CV@A.T]; F=F+[[q+n0 for q in f] for f in CF]
    if np.linalg.det(A)<0: F=[f[::-1] for f in F]; UV=UV.reshape(len(g['F']),-1,2)[:,::-1]
    me=D.meshes.new(nm); me.from_pydata(V.tolist(),[],F); me.uv_layers.new(name='UV').data.foreach_set('uv',np.r_[UV.reshape(-1,2),np.tile(dark,(sum(map(len,CF)),1))].ravel()); me.materials.append(hm); me.materials.append(im); me.polygons.foreach_set('use_smooth',np.ones(len(F),bool))
    print('HAND',nm,s,'old',np.array(o.bound_box).min(0).round(3),np.array(o.bound_box).max(0).round(3),'new',V.min(0).round(3),V.max(0).round(3)); o.data=me; ink.thickness*=.6; ink.material_offset=1
D.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a[0]),compress=True)

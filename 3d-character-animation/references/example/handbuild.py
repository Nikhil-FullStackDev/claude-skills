"""blender -b --python anim/handbuild.py -- MPFB_DATA_DIR out.npz : an anatomical hand (MakeHuman base mesh, released as CC0) cut off at the wrist, with fingerless glove, nails, creases and finger joints.
Written for the left hand in the local frame of handpose.py (X wrist -> fingers, Y thumb side, Z out of the palm); the right one is its mirror image."""
import bpy,sys,json,gzip,os,numpy as np; a=sys.argv[sys.argv.index('--')+1:]; sys.path.insert(0,'anim'); import handpose as H; D=a[0]; u=H.u; ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
GLOVE,GLIGHT,HEM,SKIN,SHADE,CREASE,NAIL=range(7)
V=[];Fa=[];G={};g=None;VT=[];Ft=[]
for l in open(D+'/3dobjs/base.obj'):
    if l[:2]=='v ': V.append([float(x) for x in l.split()[1:4]])
    elif l[:3]=='vt ': VT.append([float(x) for x in l.split()[1:3]])
    elif l[:2]=='g ': g=l[2:].strip()
    elif l[:2]=='f ':
        q=[int(x.split('/')[0])-1 for x in l.split()[1:]]; G.setdefault(g,set()).update(q)
        if g=='body': Fa.append(q); Ft.append([int(x.split('/')[1])-1 for x in l.split()[1:]])
V=np.array(V)
def target(n,k):
    p=f'{D}/targets/{n}.target.gz'
    for l in gzip.open(p,'rt'):
        q=l.split()
        if len(q)==4 and q[0]!='#': V[int(q[0])]+=k*np.array([float(x) for x in q[1:]])
target('macrodetails/caucasian-male-young',1.); target('macrodetails/universal-male-young-maxmuscle-averageweight',.5); target('hands/l-hand-fingers-length-incr',.35); target('hands/l-hand-fingers-diameter-incr',.45)
WJ=json.load(open(D+'/rigs/standard/weights.default.json'))['weights']; jc=lambda n:V[list(G['joint-l-'+n])].mean(0)
NM={'thumb':1,'I':2,'M':3,'R':4,'P':5}; JT={f:[jc(f'finger-{k}-{i}') for i in(1,2,3,4)] for f,k in NM.items()}; wr=jc('hand') if 'joint-l-hand' in G else None
if wr is None: print([k for k in G if 'l-' in k and 'joint' in k]); wr=jc('hand-1')
X=u(np.mean([JT['I'][0],JT['M'][0],JT['M'][0],JT['R'][0]],0)-wr); Y=JT['I'][0]-JT['P'][0]; Y=u(Y-(Y@X)*X); Z=np.cross(X,Y); A=np.stack([X,Y,Z],1)
fl=sum(np.linalg.norm(JT['M'][i+1]-JT['M'][i]) for i in range(3))+np.linalg.norm(JT['M'][0]-wr); K=H.SIZE/fl; loc=lambda p:(np.asarray(p)-wr)@A*K; P=loc(V); JT={f:np.array([loc(p) for p in q]) for f,q in JT.items()}
if JT['I'][0][0]<0: raise SystemExit('frame')
# faces of the hand; weights: all metacarpals and the wrist count as 'hand'
keep=np.zeros(len(V),bool); own=np.zeros(len(V))
W=np.zeros((len(V),len(H.BN)+1),np.float32); bi={b:i for i,b in enumerate(H.BN)}; hb=len(H.BN)
for n,q in WJ.items():
    if not n.endswith('.L'): continue
    b=None
    if n.startswith('finger'): k,i=n[6],n[8]; f={v:c for c,v in NM.items()}[int(k)]; b=bi[('T' if f=='thumb' else f)+i]
    elif n.startswith(('metacarpal','wrist','lowerarm02')): b=hb
    if b is None: continue
    for v,w in q: W[v,b]+=w; own[v]+=w*(b!=hb or not n.startswith('lowerarm'))
keep=(W.sum(1)>.3)&(P[:,0]>-.05)&(np.linalg.norm(P,axis=1)<.3); kf=[i for i,q in enumerate(Fa) if keep[q].all()]; F=[Fa[i] for i in kf]; UV=np.array(VT)[np.concatenate([Ft[i] for i in kf])]; UV=(UV-UV.min(0))/(np.ptp(UV,axis=0).max()*1.02)+.008
used=np.unique(np.concatenate(F)); mp=-np.ones(len(V),int); mp[used]=np.arange(len(used)); F=[[int(mp[i]) for i in q] for q in F]; P=P[used]; W=W[used]; W/=W.sum(1,keepdims=True)
# texture islands: same scale everywhere, packed on shelves
key={}; par=list(range(len(F))); uq=UV.reshape(-1,4,2)
def root(i):
    while par[i]!=i: par[i]=par[par[i]]; i=par[i]
    return i
for i,q in enumerate(F):
    for k in range(4):
        t=(q[k],*np.round(uq[i,k],5)); j=key.setdefault(t,i); par[root(i)]=root(j)
rt=np.array([root(i) for i in range(len(F))]); isl=[]
for r_ in np.unique(rt):
    f_=np.nonzero(rt==r_)[0]; q=uq[f_]; p3=P[np.array([F[i] for i in f_])]; ar=lambda x:(np.linalg.norm(np.cross(x[:,2]-x[:,0],x[:,3]-x[:,1]),axis=-1)/2).sum(); k=np.sqrt(ar(p3)/max(ar(np.dstack([q,np.zeros(q.shape[:2])])),1e-12)); q=q*k; best=min(((np.ptp((q@np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])).reshape(-1,2),axis=0).prod(),t) for t in np.radians(range(0,90,3)))); t=best[1]; q=q@np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]]); q=q-q.reshape(-1,2).min(0); e_=np.ptp(q.reshape(-1,2),axis=0); isl.append((f_,q if e_[0]>=e_[1] else q[:,:,::-1]))
isl.sort(key=lambda x:-x[1][:,:,1].max()); gap=.004
def pack(L):
    x=y=h_=0.; o_=[]
    for f_,q in isl:
        w_,g_=q.reshape(-1,2).max(0)+gap
        if x+w_>L: x=0; y+=h_; h_=0
        if w_>L: return None
        o_.append((x,y)); x+=w_; h_=max(h_,g_)
    return o_ if y+h_<=L else None
L=next(l for l in np.arange(.05,3,.004) if pack(l)); print('texture mm per texel %.2f'%(L/1024*1000),'islands',len(isl))
for (f_,q),(x_,y_) in zip(isl,pack(L)): uq[f_]=(q+[x_+gap/2,y_+gap/2])/L
UV=uq.reshape(-1,2)
me=bpy.data.meshes.new('h'); me.from_pydata(P.tolist(),[],F); me.uv_layers.new(name='UV').data.foreach_set('uv',UV.ravel()); o=bpy.data.objects.new('h',me); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.objects.active=o; o.select_set(True)
for j in range(W.shape[1]):
    g_=o.vertex_groups.new(name=str(j))
    for v in np.nonzero(W[:,j]>1e-4)[0]: g_.add([int(v)],float(W[v,j]),'REPLACE')
m=o.modifiers.new('s','SUBSURF'); m.levels=1; bpy.ops.object.modifier_apply(modifier='s'); me=o.data; n=len(me.vertices); P=np.array([v.co for v in me.vertices]); W=np.zeros((n,W.shape[1]),np.float32)
for v in me.vertices:
    for q in v.groups: W[v.index,q.group]=q.weight
W/=W.sum(1,keepdims=True); F=np.array([list(p.vertices) for p in me.polygons]); N=np.array([v.normal for v in me.vertices]); uv=np.empty(len(me.loops)*2); me.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,4,2)
# joints: axis every finger bends about, angles the mesh is modelled with
ax,A0={},{}
for f in H.F:
    j=JT[f]; d=[u(j[i+1]-j[i]) for i in range(3)]; fo=u(j[3]-j[0]); y=np.array([0,1.,0]); y=u(y-(y@fo)*fo); e=-y      # rotation about -Y closes
    ang=lambda p,q:np.degrees(np.arctan2(np.cross(p,q)@e,p@q-(p@e)*(q@e))); x0=np.array([1.,0,0]); A0[f]=[ang(x0,d[0]),np.degrees(np.arctan2(fo[1],fo[0])),ang(d[0],d[1]),ang(d[1],d[2])]; ax[f]=e
j=JT['thumb']; d=[u(j[i+1]-j[i]) for i in range(3)]; tl=j[3]-j[1]
# the thumb bends towards its pad: away from its nail; nail side = mean normal of the outer skin of the last bone
# half bones at knuckle and middle joint
for f in H.F:
    for a_,h_,b_ in((None,'1a','1'),('1','2a','2')):
        i0=hb if a_ is None else bi[f+a_]; i1,ih=bi[f+b_],bi[f+h_]; q=np.minimum(W[:,i0],W[:,i1]); W[:,i0]-=q; W[:,i1]-=q; W[:,ih]+=2*q
# material and cloth thickness: station along each finger
def chain(p,j):
    best=None; s0=0
    for i in range(3):
        ab=j[i+1]-j[i]; l=np.linalg.norm(ab); t=(p-j[i])@ab/l/l; tc=np.clip(t,0 if i else -.6,1 if i<2 else 1.6); dd=np.linalg.norm(p-j[i]-tc[:,None]*ab,axis=1); s=s0+tc*l; best=(dd,s) if best is None else (np.minimum(dd,best[0]),np.where(dd<best[0],s,best[1])); s0+=l
    return best
fi=np.stack([W[:,[bi[f+k] for k in('1a','1','2a','2','3')]].sum(1) for f in H.F]+[W[:,[bi['T1'],bi['T2'],bi['T3']]].sum(1)],1); who=np.where(fi.max(1)>.02,fi.argmax(1),-1); st=np.full(n,-1.); tot=np.zeros(5); hem=np.zeros(5); ends=[]
for i,f in enumerate([*H.F,'thumb']):
    j=JT[f]; l=np.linalg.norm(np.diff(j,axis=0),axis=1); d_,s_=chain(P,j); st[who==i]=s_[who==i]; tot[i]=l.sum(); hem[i]=l[0]*H.HEM if f!='thumb' else l[0]+l[1]*H.HEMT; ends.append(np.cumsum(l)[:2])
gl=(who<0)|(st<hem[who]); off=np.where(gl,.0011,0); near=(who>=0)&gl&(st>hem[who]-.0045); off+=near*.0007; P=P+N*off[:,None]
# picture of the skin and glove: every texel knows its place on the hand, so borders are smooth curves and not mesh edges
TX_=1024; pos=np.zeros((TX_,TX_,3)); nor=np.zeros((TX_,TX_,3)); hit=np.zeros((TX_,TX_),bool)
for t in((0,1,2),(0,2,3)):
    for q,w in zip(F[:,t],uv[:,t]):
        p=w*TX_-.5; lo=np.maximum(np.floor(p.min(0)-1.5).astype(int),0); hi=np.minimum(np.ceil(p.max(0)+1.5).astype(int),TX_-1); yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]; d=(p[1]-p[0],p[2]-p[0]); de=d[0][0]*d[1][1]-d[0][1]*d[1][0]
        if abs(de)<1e-9: continue
        ex,ey=xx-p[0,0],yy-p[0,1]; b1=(ex*d[1][1]-ey*d[1][0])/de; b2=(d[0][0]*ey-d[0][1]*ex)/de; b0=1-b1-b2; mn=np.minimum(np.minimum(b0,b1),b2); ins=mn>=-1e-6; m=ins|((mn>-.9)&~hit[yy,xx])
        B_=np.stack([b0,b1,b2],-1); B_=np.clip(B_,0,1); B_/=B_.sum(-1,keepdims=True); pos[yy[m],xx[m]]=B_[m]@P[q]; nor[yy[m],xx[m]]=B_[m]@N[q]; hit[yy[ins],xx[ins]]=True
p_=pos.reshape(-1,3); n_=nor.reshape(-1,3); n_=n_/np.maximum(np.linalg.norm(n_,axis=1,keepdims=True),1e-9); ds,stt=[],[]
for i,f in enumerate([*H.F,'thumb']): d_,s_=chain(p_,JT[f]); l0=np.linalg.norm(JT[f][1]-JT[f][0]); ds.append(d_+np.maximum((0 if f!='thumb' else l0*.75)-s_,0)*.6); stt.append(s_)
ds,stt=np.array(ds),np.array(stt); w_=ds.argmin(0); s_=stt[w_,np.arange(len(w_))]; on=ds.min(0)<.019; C=dict(glove='#18171c',light='#2d2b34',hem='#383540',skin='#e8b793',shade='#cc9270',line='#a3654c',nail='#f3d2be'); C={k:np.array([int(v[i:i+2],16) for i in(1,3,5)],float) for k,v in C.items()}; I=np.tile(C['glove'],(len(p_),1)); px=.00028
def paint(c,sd): t=np.clip(.5-sd/px/2,0,1)[:,None]; I[:]=I*(1-t)+C[c]*t                 # sd: signed distance (m), negative inside
seg2=lambda q,a_,b_:np.linalg.norm(q-a_-np.clip((q-a_)@(b_-a_)/((b_-a_)@(b_-a_)),0,1)[:,None]*(b_-a_),axis=1); far=lambda c:np.where(c,0,1.)
for f in H.F:                                                                          # tendons and knuckles on the back, folds in the palm
    m=JT[f][0]; o_=np.array([m[0]*.42,m[1]*.60]); t=np.clip((p_[:,:2]-o_)@(m[:2]-o_)/((m[:2]-o_)@(m[:2]-o_)),0,1); paint('light',seg2(p_[:,:2],o_,m[:2]-[.012,0])-.0004-.0015*t+far(n_[:,2]<-.3)); paint('light',(np.hypot((p_[:,0]-m[0]-.002)/1.25,p_[:,1]-m[1])-.0046)+far(n_[:,2]<-.1))
for pt in(((.088,.030),(.076,.010),(.055,.004),(.030,.006),(.014,.010)),((.070,-.030),(.074,-.012),(.082,.004)),((.055,-.034),(.062,-.012),(.070,.010),(.074,.022))):
    from itertools import pairwise
    q=np.array(pt); t=np.linspace(0,len(q)-1,40); q=np.stack([np.interp(t,range(len(q)),q[:,k]) for k in(0,1)],1); k=np.hanning(9)[1:-1]; k/=k.sum(); q=np.stack([np.convolve(np.pad(q[:,c],3,'edge'),k,'valid') for c in(0,1)],1); paint('light',np.min([seg2(p_[:,:2],x_,y_) for x_,y_ in pairwise(q)],0)-.00055+far(n_[:,2]>.3))
for i,f in enumerate([*H.F,'thumb']):
    j=JT[f]; e=u(j[3]-j[2]); me_=on&(w_==i); L3=np.linalg.norm(j[3]-j[2])
    if f!='thumb': back=u(np.cross(e,ax[f])); back=back if back[2]<0 else -back
    else: back=np.array([0,.80,-.60]); back=u(back-(back@e)*e); TB=back
    lat=np.cross(e,back); lat=lat if lat[1]<0 else -lat; c=n_@back; cl=n_@lat; paint('skin',np.where(me_,hem[i]-s_,1.)); inside=far(me_&(s_>hem[i])); paint('shade',inside+(.62-cl)*.006); paint('shade',inside+np.abs(s_-hem[i])-.0011)          # cel shadow on the side of the little finger and under the hem
    tt=(p_-j[2])@e/L3; ld=(p_-j[2]-np.outer(tt*L3,e))@lat; hw=np.percentile(np.abs(ld[me_&hit.ravel()&(tt>.3)&(tt<.7)]),97)
    for x in ends[i][(0 if f!='thumb' else 1):]: paint('line',inside+np.maximum(np.abs(s_-x)-.00042,(c+.05)*.004)); [paint('line',inside+np.maximum(np.maximum(np.abs(s_-x-k_)-.00038,np.abs(ld)-hw*.45),(.25-c)*.004)) for k_ in(-.0018,.0018)]
    sn=((np.abs((tt-.70)/.27)**3+np.abs(ld/(hw*.66))**3)**(1/3)-1)*hw*.6; paint('line',inside+sn-.0007+far(c>.15)); paint('nail',inside+sn+far(c>.15))
    paint('hem',np.where(me_&(s_<=hem[i]),np.abs(s_-hem[i]+.0011)-.0008,1.))
img=I.reshape(TX_,TX_,3); im=bpy.data.images.new('hand',TX_,TX_); im.pixels.foreach_set(np.dstack([img/255,np.ones((TX_,TX_))]).astype(np.float32).ravel()); im.filepath_raw=os.path.abspath(a[1].replace('hands.npz','hand.png')); im.file_format='PNG'; im.save()
tp=-TB; tx=np.cross(u(JT['thumb'][2]-JT['thumb'][1]),tp); Jt={**{f+k:JT[f][i] for f in H.F for k,i in(('1a',0),('1',0),('2a',1),('2',1),('3',2))},'T1':JT['thumb'][0],'T2':JT['thumb'][1],'T3':JT['thumb'][2]}
np.savez_compressed(a[1],V=P.astype(np.float32),F=F.astype(np.int32),UV=uv.astype(np.float32),W=W.astype(np.float32),J=np.array([Jt[b] for b in H.BN]),AX=np.array([ax[f] for f in H.F]),A0=np.array([A0[f] for f in H.F]),TX=u(tx),TT=u(JT['thumb'][1]-JT['thumb'][0]),TIP=np.array([JT[f][3] for f in [*H.F,'thumb']]))
print('HAND verts',n,'faces',len(F),'size',P.min(0).round(3),P.max(0).round(3)); print('rest angles',{f:np.round(A0[f]).tolist() for f in H.F})

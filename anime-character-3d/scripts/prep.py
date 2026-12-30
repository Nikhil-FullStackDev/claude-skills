"""character.json + sheet -> resolved geometry (resolved.json) + one cleaned texture per part and view.
python prep.py character.json WORKDIR      Format: references/character_format.md
Canonical space used from here on: x = image-right in the front view, y = back (+), z = up, unit = front-view px, soles at 0."""
import sys, os, json, numpy as np
from PIL import Image
from scipy import ndimage as nd
from figmask import figure, background
CF,OUT=sys.argv[1:3]; C=json.load(open(CF,encoding='utf-8')); os.makedirs(OUT,exist_ok=True); base=os.path.dirname(os.path.abspath(CF)); V=C['views']
if 'front' not in V: raise SystemExit('a front view is required')
F=V['front']; HP=F['foot']-F['head']
sheets={}
def sheet(v):
    f=v.get('sheet',C['sheet']); 
    if f not in sheets: sheets[f]=np.asarray(Image.open(os.path.join(base,f)).convert('RGB'),float)
    return sheets[f]
def sc(n): return HP/(V[n]['foot']-V[n]['head'])
def z(n,r): return (V[n]['foot']-np.asarray(r,float))*sc(n)
def sgn(n): return -1 if n=='side' and V[n].get('facing','right')=='left' else 1
def u(n,c): return (np.asarray(c,float)-V[n]['cx'])*sc(n)*sgn(n)            # front: x   back: -x   side: -y
def hexc(h): return np.array([int(h[i:i+2],16) for i in(1,3,5)],float)
# label every figure pixel with the nearest palette colour of any part
cols=[];own=[]
for i,p in enumerate(C['parts']):
    for h in p['colors']: cols.append(hexc(h)); own.append(i)
cols=np.array(cols); LAB={}
def window(p,n):
    b=V[n]['box']; rr=np.arange(b[1],b[3])[:,None]; cc=np.arange(b[0],b[2])[None]; m=np.ones((b[3]-b[1],b[2]-b[0]),bool)
    if 'rows' in p: zz=z(n,rr); lo,hi=sorted(z('front',p['rows'])); m&=(zz>=lo)&(zz<=hi)
    if n in p.get('boxes',{}): x0,y0,x1,y1=p['boxes'][n]; m&=(cc>=x0)&(cc<x1)&(rr>=y0)&(rr<y1)
    return m
for n,v in V.items():
    b=v['box']; a=sheet(v)[b[1]:b[3],b[0]:b[2]]; bg=hexc(v['bg']) if 'bg' in v else None
    fig=figure(a,v.get('thr',C.get('thr',24)),bg); d=np.stack([np.linalg.norm(a-c,axis=2) for c in cols],-1)
    for k,o in enumerate(own):                     # a part only competes for pixels inside its own rows and box
        p=C['parts'][o]; w=window(p,n); d[...,k][~w]=1e6
    LAB[n]=(a,fig,d.argmin(-1))
def region(i,n):
    p=C['parts'][i]; a,fig,l=LAB[n]; b=V[n]['box']; same=[k for k,o in enumerate(own) if set(map(tuple,[cols[k]]))&set(map(tuple,[hexc(h) for h in p['colors']]))]
    m=fig&np.isin(l,same)&window(p,n)
    m=nd.binary_opening(m,iterations=1); q,k=nd.label(m)
    if k: s=nd.sum(m,q,range(1,k+1)); m=np.isin(q,1+np.where(s>max(6,s.max()*.02))[0])
    return m
REG={(i,n):region(i,n) for i in range(len(C['parts'])) for n in V}
def sm(v,k):
    v=nd.median_filter(np.asarray(v,float),min(5,len(v)),mode='nearest'); return nd.gaussian_filter1d(v,k,mode='nearest') if k else v
def extents(i,n,zs,which='all'):
    m=REG[i,n]; b=V[n]['box']; o=np.full((len(zs),2),np.nan)
    for j,q in enumerate(zs):
        r=int(round(V[n]['foot']-q/sc(n)))-b[1]
        if not 0<=r<m.shape[0]: continue
        c=np.where(m[r])[0]+b[0]
        if which=='left': c=c[c<V[n]['cx']]
        if which=='right': c=c[c>=V[n]['cx']]
        if len(c)>1: e=np.sort(u(n,[c[0]-.5,c[-1]+1.5])); o[j]=e
    ok=~np.isnan(o[:,0]); 
    if ok.sum()<2: return None
    for k in(0,1): o[~ok,k]=np.interp(np.flatnonzero(~ok),np.flatnonzero(ok),o[ok,k])
    return o
def shape(i,s):
    s=dict(s); t=s['type']
    if t=='loft':
        if s.get('rows')=='auto' or 'auto' in s:
            r0,r1=s['auto']; zs=np.arange(*sorted(z('front',[r0,r1])),s.get('step',4)*1.0); f=extents(i,'front',zs,s.get('which','all'))
            if f is None: raise SystemExit(f"{C['parts'][i]['name']}: no pixels of its colours between rows {r0}-{r1}; check colors/rows/boxes")
            if 'depth' in s: D=np.array(s['depth'],float); o=np.argsort(z('front',D[:,0])); dz=z('front',D[:,0])[o]; e=[u('side',D[o,k]) for k in(1,2)]; fr,bk=(-np.interp(zs,dz,np.maximum(*e)),-np.interp(zs,dz,np.minimum(*e)))
            else:
                e=extents(i,'side',zs) if 'side' in V and 'depth_ratio' not in s else None
                if e is not None: fr,bk=-e[:,1],-e[:,0]
                else: w=(f[:,1]-f[:,0])*s.get('depth_ratio',.7)/2; fr,bk=s.get('yc',0)-w,s.get('yc',0)+w
            k=s.get('smooth',2); T=np.stack([zs,sm(f[:,0],k),sm(f[:,1],k),sm(fr,k),sm(bk,k)],1)
        else:                       # [row, front xl, front xr, side col of front edge, side col of back edge]
            R=np.array(s['rows'],float); x=np.sort(np.stack([u('front',R[:,1]),u('front',R[:,2])],1),1)
            y=np.sort(np.stack([-u('side',R[:,3]),-u('side',R[:,4])],1),1) if 'side' in V else np.sort(-R[:,3:5],1); T=np.concatenate([z('front',R[:,:1]),x,y],1)
        s['T']=T.tolist()
    elif t=='limb': s['P']=[[*pt(q[:3]),q[3]] for q in s['points']]
    elif t in('ball','plane'): s['P']=[*pt(s['center'])]
    if "yaw" in s: P=np.array(s.get('T') or s['P']); s['pivot']=[float((P[:,1].min()+P[:,2].max())/2),float((P[:,3].min()+P[:,4].max())/2)] if t=='loft' else s['P'][:2]
    for k in('auto','rows','points','center','depth'): s.pop(k,None)
    return s
def pt(q): return [float(u('front',q[0])),float(-u('side',q[1])) if 'side' in V else float(-q[1]),float(z('front',q[2]))]
def edges(m,cx):
    """Per row: outer and inner edges of the two halves (legs), smoothed; for a one-piece part the inner edges meet in the middle."""
    E=np.full((m.shape[0],4),np.nan)
    for r in range(m.shape[0]):
        c=np.flatnonzero(m[r])
        if len(c)<4: continue
        g=np.diff(c); k=g.argmax(); mid=(c[0]+c[-1])/2; two=g[k]>4 and abs(c[k]-mid)<(c[-1]-c[0])*.4; E[r]=[c[0],c[k] if two else mid-.5,c[k+1] if two else mid+.5,c[-1]+1]
    ok=~np.isnan(E[:,0]); 
    for k in range(4): E[:,k]=nd.gaussian_filter1d(np.interp(np.arange(len(E)),np.flatnonzero(ok),E[ok,k]),1.5)
    return E
def fitted(i,n,a,m):
    """Stretch view n row by row so that its outline equals the front outline seen from behind."""
    f=REG[i,'front']; bf,b=V['front']['box'],V[n]['box']; Ef=edges(f,0); Eb=edges(m,0); A=a.copy(); M=m.copy(); x=np.arange(m.shape[1])
    for r in np.flatnonzero(m.any(1)):
        q=int(round(V['front']['foot']-z(n,b[1]+r)))-bf[1]
        if not 0<=q<len(Ef) or not f[q].any(): continue
        t=-(Ef[q][::-1]+bf[0]-V['front']['cx'])/sc(n)+V[n]['cx']-b[0]; t=np.maximum.accumulate(t+np.arange(4)*1e-3); u0=np.interp(x,t,Eb[r],left=-1,right=-1); u0=np.where(x<t[0],Eb[r][0]+x-t[0],np.where(x>t[3],Eb[r][3]+x-t[3],u0))
        for c in range(3): A[r,:,c]=np.interp(u0,x,a[r,:,c])
        M[r]=np.interp(u0,x,m[r].astype(float))>.5
    return A,M
K=C.get('tex_scale',6); res=dict(height_m=C.get('height_m',1.7),height_px=HP,parts=[])
def texture(i,n,name):
    edge=C['parts'][i].get('edge',C.get('edge_px',1.4))
    a,fig,l=LAB[n]; b=V[n]['box']; m=REG[i,n]; mine=set(C['parts'][i]['colors']); oth=np.zeros_like(m)
    for j,p in enumerate(C['parts']):
        if j!=i and not mine&set(p['colors']): oth|=REG[j,n]
    if m.sum()<20: return None
    if n in C['parts'][i].get('fit',[]): a,m=fitted(i,n,a,m); oth=oth&False
    y,x=np.where(m); x0,x1,y0,y1=max(x.min()-3,0),min(x.max()+4,m.shape[1]),max(y.min()-3,0),min(y.max()+4,m.shape[0]); s=max(2,int(round(K*sc(n)))); m=m[y0:y1,x0:x1]; oth=oth[y0:y1,x0:x1]; a=a[y0:y1,x0:x1]
    h,k=nd.label(~m); 
    if k: q=nd.sum(~m,h,range(1,k+1)); m=m|(np.isin(h,1+np.where(q<m.sum()*.01)[0])&~oth)      # keep thin drawn lines inside the part
    up=lambda v,o:nd.zoom(v,s,order=o,mode='nearest',grid_mode=True); M=nd.gaussian_filter(up(m.astype(float),1),s*.35)>.5; I=nd.binary_erosion(M,iterations=max(1,int(s*edge)),border_value=0)
    pure=C['parts'][i].get('pure')
    if pure:                                       # drop anything whose colour is not this part's (page, skin, eyes showing between strands)
        ok=np.min([np.linalg.norm(a-hexc(h),axis=2) for h in C['parts'][i]['colors']+C['parts'][i].get('lines',[])],0)<pure; J=I&(up(ok.astype(float),1)>.6)
        core=np.min([np.linalg.norm(a-hexc(h),axis=2) for h in C['parts'][i]['colors']],0)<pure; J&=(up(core.astype(float),1)>.6)|(nd.distance_transform_edt(M)>3.5*s)      # line colours only count well inside
        if J.sum()>50: I=J
    if I.sum()<50: I=M
    A=np.stack([up(a[...,c],3) for c in range(3)],-1); A=A+C.get('sharpen',.6)*(A-np.stack([nd.gaussian_filter(A[...,c],s*.6) for c in range(3)],-1))
    src=C['parts'][i].get('source',{}).get(n)
    if src:                                        # the same thing drawn bigger elsewhere on the sheet: two matching points per axis
        full=sheet(V[n]); f=lambda p,q:p[0][0]+(q-p[0][1])*(p[1][0]-p[0][0])/(p[1][1]-p[0][1]); yy,xx=np.mgrid[:M.shape[0],:M.shape[1]]; X=f(src['x'],b[0]+x0+(xx+.5)/s-.5); Y=f(src['row'],b[1]+y0+(yy+.5)/s-.5)
        A=np.stack([nd.map_coordinates(full[...,c],[Y,X],order=3,mode='nearest') for c in range(3)],-1); dd=lambda H:np.min([np.linalg.norm(A-hexc(h),axis=2) for h in H],0); P=C['parts'][i]; w=src['box']; inb=(X>w[0])&(X<w[2])&(Y>w[1])&(Y<w[3])
        g=nd.binary_opening((dd(P['colors'])<(pure or 45))&inb,iterations=2); q,k=nd.label(g); g=q==1+np.argmax(nd.sum(g,q,range(1,k+1))); body=nd.binary_closing(g,iterations=int(s*.9)); I=g|(body&(dd(P['colors']+P.get('lines',[]))<(pure or 45))); I&=nd.binary_erosion(body,iterations=int(s*.6)); M=body
    ix=nd.distance_transform_edt(~I,return_distances=False,return_indices=True); far=np.clip(nd.distance_transform_edt(~M)/(3*s),0,1)[...,None]; A=A[tuple(ix)]
    A=A*(1-far)+np.stack([nd.gaussian_filter(A[...,c],3*s) for c in range(3)],-1)*far                # hidden areas: soft guess, no streaks
    ramp=C['parts'][i].get('ramp')
    if ramp:                                       # keep only the drawing's light and dark, in this part's own colours: [[brightness 0-255, colour],...]
        L=nd.gaussian_filter(A@[.3,.59,.11],s*.12); A=np.stack([np.interp(L,[q[0] for q in ramp],[hexc(q[1])[c] for q in ramp]) for c in range(3)],-1)
    if sgn(n)<0: A=A[:,::-1]
    Image.fromarray(np.clip(A,0,255).astype('uint8')).save(f'{OUT}/{name}'); e=np.sort(u(n,[b[0]+x0,b[0]+x1])); return dict(file=name,u=[float(e[0]),float(e[1])],z=[float(z(n,b[1]+y1)),float(z(n,b[1]+y0))])
for i,p in enumerate(C['parts']):
    q={k:v for k,v in p.items() if k not in('shapes','rows','boxes','locks','cap','source')}
    if '_' in p['name']: raise SystemExit('part names must not contain "_"')
    q['shapes']=[shape(i,s) for s in p.get('shapes',[])]
    if 'cap' in p: c=p['cap']; q['cap']=dict(c=pt(c['center']),r=[c['radii'][0]*1.0,c['radii'][1]*1.0,c['radii'][2]*1.0],drop=c.get('drop',0))
    if 'locks' in p: q['locks']=[dict(L,P=[[float(u(L['view'],c)),float(z(L['view'],r))] for c,r in L['pts']],width=L['width']*sc(L['view'])) for L in p['locks']]; [L.pop('pts') for L in q['locks']]
    q['tex']={n:t for n in V for t in [texture(i,n,f"{p['name']}-{n}.png")] if t}
    for n,h in p.get('drawn',{}).items():          # your own redrawn picture instead of the sheet's pixels
        w=h['cols']; e=[float(v) for v in (w if p.get('turn') and n!='side' else np.sort(u(n,w)))]; q['tex'][n]=dict(file=os.path.abspath(os.path.join(base,h['file'])),u=e,z=[float(z('front',h['rows'][1])),float(z('front',h['rows'][0]))])
    if 'nose' in p: q['nose']=dict(p['nose'],z=float(z('front',p['nose']['row'])))
    if 'face' in p: w=p['face']['window']; q['face']=dict(u=[float(u('front',w[0])),float(u('front',w[2]))],z=[float(z('front',w[3])),float(z('front',w[1]))],images={k:os.path.abspath(os.path.join(base,f)) for k,f in p['face']['images'].items()})
    res['parts'].append(q); print(p['name'],'pixels:',{n:int(REG[i,n].sum()) for n in V})
json.dump(res,open(OUT+'/resolved.json','w'))
# picture of which pixels each part claimed: look at this before building
for n in V:
    a,fig,l=LAB[n]; o=a*.35; rng=np.random.RandomState(3)
    for i,p in enumerate(C['parts']): o[REG[i,n]]=o[REG[i,n]]*.5+rng.randint(60,255,3)*.75
    Image.fromarray(np.clip(o,0,255).astype('uint8')).resize((o.shape[1]*2,o.shape[0]*2),0).save(f'{OUT}/regions_{n}.png')

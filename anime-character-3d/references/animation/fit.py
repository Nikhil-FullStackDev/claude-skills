"""3D motion from the marks: joints of every frame are optimised together. Terms: reprojection, true bone lengths, body yaw, depth hints,
hinge direction of knees and elbows, planted feet, small accelerations. Camera: 3.5 m away, 0.55 m high, free zoom and tilt shift per frame."""
import sys,numpy as np,torch; sys.path.insert(0,'anim'); from marks import load,J; from rest import R
torch.set_num_threads(8); M=load(); F0,F1=62,360; n=F1-F0+1; D,HC=3.5,.55
N='H N SR ER FR SL EL FL P QR KR AR TR QL KL AL TL'.split(); I={a:i for i,a in enumerate(N)}
L=lambda a,b:float(np.linalg.norm(R[a]-R[b]))
B=[(a,b,.5*(L(a,b)+L(a.replace('R','~').replace('L','R').replace('~','L') if len(a)==2 else a,b.replace('R','~').replace('L','R').replace('~','L') if len(b)==2 else b))) for a,b in
 [('P','N'),('N','H'),('N','SR'),('N','SL'),('SR','SL'),('SR','ER'),('ER','FR'),('SL','EL'),('EL','FL'),('P','QR'),('P','QL'),('QR','QL'),('QR','KR'),('KR','AR'),('AR','TR'),('QL','KL'),('KL','AL'),('AL','TL'),('KR','TR'),('KL','TL')] if (a,b) not in(('KR','TR'),('KL','TL'))]
BL={(a,b):l for a,b,l in B}; print({k:round(v,3) for k,v in BL.items()})
ks=sorted(M); Vis=np.stack([~np.isnan(M[k]['p'][:,0]) for k in ks])
for j in range(15):   # hidden joints: interpolated as a start, never scored
    for c in(0,1):
        q=np.array([M[k]['p'][j,c] for k in ks]); q=np.interp(ks,np.array(ks)[Vis[:,j]],q[Vis[:,j]])
        for k,v in zip(ks,q): M[k]['p'][j,c]=v
Vis=torch.tensor(np.where(Vis,1.,.12),dtype=torch.float64)
kf=torch.tensor([k-F0 for k in ks]); obs=torch.tensor(np.stack([M[k]['p'] for k in ks]),dtype=torch.float64); oi=[I[j] for j in J]
fr=np.arange(F0,F1+1); yaw=torch.tensor(np.interp(fr,ks,[M[k]['yaw'] for k in ks])); ky=yaw[kf]
W=torch.tensor([1.,1,.8,.8,1.2,.8,.8,1.2,.8,1.2,1.4,.8,1.2,1.4,.8],dtype=torch.float64)
H={k:[] for k in B and [(a,b) for a,b,_ in B]}
mp=dict(eR=('SR','ER'),fR=('ER','FR'),eL=('SL','EL'),fL=('EL','FL'),kR=('QR','KR'),aR=('KR','AR'),kL=('QL','KL'),aL=('KL','AL'),N=('P','N'))
hint=[(i,I[mp[h][0]],I[mp[h][1]],v,BL[mp[h]]) for i,k in enumerate(ks) for h,v in M[k]['h'].items()]; hi,ha,hb=(torch.tensor([h[j] for h in hint]) for j in range(3)); hv,hl=(torch.tensor([h[j] for h in hint],dtype=torch.float64) for j in(3,4))
# a hint only decides towards / away; how much follows from the drawn length of the bone at the known size
# contact per frame: both neighbouring keys agree
def ct(s): return torch.tensor([all(s in M[k]['ct'] for k in(max([q for q in ks if q<=f] or [ks[0]]),min(q for q in ks if q>=f))) for f in fr])
cR,cL=ct('R'),ct('L'); ba,bb=(torch.tensor([I[x[j]] for x in B]) for j in(0,1)); bl=torch.tensor([x[2] for x in B],dtype=torch.float64)
# start: flat, right scale
from size import SC
s0=np.interp(fr,list(SC),list(SC.values())); gy=np.interp(fr,[62,78,125,180,205,215,221,227,236,251,262,274,290,310,360],[470,470,480,485,490,465,430,430,425,468,470,462,480,490,485])
p0=np.stack([np.interp(fr,ks,obs[:,j,c]) for j in range(15) for c in(0,1)],1).reshape(n,15,2); X=np.zeros((n,17,3))
for j,nm in enumerate(J): X[:,I[nm],0]=(p0[:,j,0]-384)/s0; X[:,I[nm],2]=(gy-p0[:,j,1])/s0
right=np.stack([-np.cos(yaw),-np.sin(yaw),0*yaw],1)
X[:,I['QR']]=X[:,I['P']]+.08*right; X[:,I['QL']]=X[:,I['P']]-.08*right
for a,s in(('SR',1),('SL',-1)): X[:,I[a],1]+=s*.18*right[:,1]
# start with limbs already on the right side in depth: from a flat start a foreshortened arm folds instead of reaching out
from extra import PUNCH
def hy(h,d):
    q=[(k,M[k]['h'].get(h)) for k in ks]; q=[(k,v) for k,v in q if v is not None]; near=np.array([min(abs(f-k) for k,_ in q) if q else 99 for f in fr]); v=np.interp(fr,[k for k,_ in q],[v for _,v in q]) if q else np.full(n,d); w=np.clip(1-(near-2)/6,0,1); return v*w+d*(1-w)
RV={}; LA={s:BL[('S'+s,'E'+s)]+BL[('E'+s,'F'+s)] for s in 'RL'}
for s in 'RL':
    v=np.full(n,np.nan)
    for seg in PUNCH[s]: k,q=zip(*seg); m=(fr>=k[0])&(fr<=k[-1]); v[m]=np.interp(fr[m],k,q)
    RV[s]=v; m=~np.isnan(v); e,f_=hy('e'+s,-.1),hy('f'+s,-.5); e=np.where(m,np.where(np.nan_to_num(v)>.6,-np.nan_to_num(v),.55-1.1*np.nan_to_num(v)),e); f_=np.where(m,-2*np.nan_to_num(v)-e,f_).clip(-1,1)
    X[:,I['E'+s],1]=X[:,I['S'+s],1]+e*BL[('S'+s,'E'+s)]; X[:,I['F'+s],1]=X[:,I['E'+s],1]+f_*BL[('E'+s,'F'+s)]
    yn=yaw.numpy(); bend=(-np.cos(yn))*.15; X[:,I['K'+s],1]=X[:,I['Q'+s],1]+bend; X[:,I['T'+s],1]=X[:,I['A'+s],1]-np.cos(yn)*.1
RVt={s:torch.tensor(np.nan_to_num(RV[s])) for s in 'RL'}; RVm={s:torch.tensor(~np.isnan(RV[s])) for s in 'RL'}
Vn=Vis.numpy()>.5; hw=np.ones(len(hint))
for m,(i,a,b,v,l) in enumerate(hint):
    na,nb=N[a],N[b]
    if na in J and nb in J and na[0] in 'SE' and Vn[i,J.index(na)] and Vn[i,J.index(nb)]:
        q=np.linalg.norm((obs[i,J.index(na)]-obs[i,J.index(nb)]).numpy())/(s0[ks[i]-F0]*l); hv[m]=float(np.sign(v if v else -1)*np.sqrt(max(0,1-min(q,1)**2)))
X=torch.tensor(X,requires_grad=True); lf=torch.tensor(np.log(s0),requires_grad=True); g=torch.tensor(gy.copy(),requires_grad=True); s0t,gyt=torch.tensor(s0),torch.tensor(gy)
fwd=torch.stack([torch.sin(yaw),-torch.cos(yaw),0*yaw],1); rt=torch.tensor(right)
def proj(X,lf,g): f=torch.exp(lf)*D; hz=g-f*HC/D; d=D+X[...,1]; return torch.stack([384+f[:,None]*X[...,0]/d,hz[:,None]+f[:,None]*(HC-X[...,2])/d],-1)
rho=lambda r,c:(torch.sqrt(1+(r/c)**2)-1)*c*c*2
fast=torch.tensor(np.interp(fr,[62,140,146,176,182,300,312,360],[1.6,1.6,.35,.35,.09,.09,.9,1.6])[1:-1])
# arms strike and return within 2-3 frames, so they get far less smoothing than legs and trunk (which look choppy without it)
farm=torch.tensor(np.interp(fr,[62,138,144,182,300,310,325,360],[1.6,1.6,.03,.03,.03,.3,1.2,1.6])[1:-1]); SM=fast[:,None].repeat(1,17); 
for j_ in('ER','FR','EL','FL'): SM[:,I[j_]]=farm
for j_ in('SR','SL'): SM[:,I[j_]]=torch.minimum(fast,farm*4)
opt=torch.optim.Adam([dict(params=[X],lr=.01),dict(params=[lf],lr=.002),dict(params=[g],lr=.3)]); T=2600
for it in range(T):
    if it in(1500,2200):
        for q in opt.param_groups: q['lr']*=.3
    opt.zero_grad(); wb=min(1,it/1000)
    r=(proj(X,lf,g)[kf][:,oi]-obs).norm(dim=-1); e=(rho(r+1e-6,12.)*W*Vis).sum()/16
    d=X[:,bb]-X[:,ba]; ln=d.norm(dim=-1); e=e+(((ln-bl)/bl)**2).sum()*(60+900*wb)
    t=lambda a:X[:,I[a]]
    e=e+((t('P')-(t('QR')+t('QL'))/2)**2).sum()*3000+((t('N')-(t('SR')+t('SL'))/2-torch.tensor([0,0,.04]))**2).sum()*200
    for a,b,w in(('SL','SR',14.),('QL','QR',10.)): u=t(b)-t(a); e=e+w*(1-(u*rt).sum(-1)/(u.norm(dim=-1)+1e-6)).sum()
    dy=(X[kf[hi],hb,1]-X[kf[hi],ha,1])/hl; e=e+14*((dy-hv)**2).sum()
    # arms stay outside the trunk (elliptic cylinder P-N), shins apart: only depth is free, so this is where it goes
    ax=t('N')-t('P'); al=ax.norm(dim=-1,keepdim=True); az=ax/al; lt=t('SR')-t('SL'); lt=lt-(lt*az).sum(-1,keepdim=True)*az; lt=lt/(lt.norm(dim=-1,keepdim=True)+1e-6); fw=torch.linalg.cross(az,lt)
    for s in 'RL':
        for q in (.25,.5,.75,1.,1.2):
            pt=t('E'+s)+(t('F'+s)-t('E'+s))*q-t('P'); hh=(pt*az).sum(-1)/al[:,0]; ed=torch.sqrt(((pt*lt).sum(-1)/.185)**2+((pt*fw).sum(-1)/.155)**2+1e-6); e=e+25*wb*(torch.relu(1.05-ed)**2*torch.sigmoid((hh+.12)*30)*torch.sigmoid((1.0-hh)*30)).sum()
    for q in (.3,.6,.9):
        for q2 in (.3,.6,.9): d_=(t('KR')*(1-q)+t('AR')*q-t('KL')*(1-q2)-t('AL')*q2).norm(dim=-1); e=e+600*wb*(torch.relu(.135-d_)**2).sum()
    for s in 'RL':
        m=RVm[s]; q=(t('S'+s)[m,1]-t('F'+s)[m,1])/LA[s]; e=e+220*((q-RVt[s][m])**2).sum()
    for s in 'RL': # knees bend forward, elbows backward / down
        uu=t('K'+s)-t('Q'+s); vv=t('A'+s)-t('K'+s); lat=t('QL')-t('QR'); sn=(torch.linalg.cross(uu,vv)*lat).sum(-1)/(uu.norm(dim=-1)*vv.norm(dim=-1)*lat.norm(dim=-1)+1e-6); e=e+300*(torch.relu(.10-sn)**2).sum()  # a knee folds the shin to the back of the thigh, wherever the leg points
        el=t('E'+s)-(t('S'+s)+t('F'+s))/2; e=e+60*(torch.relu((el*fwd).sum(-1)+.0)**2).sum()+20*(torch.relu(el[:,2]-.03)**2).sum()
        ft=t('T'+s)-t('A'+s); sh=t('A'+s)-t('K'+s); e=e+60*(((ft*sh).sum(-1)/(.22*.4)-.25)**2).sum()*.05
        c=cR if s=='R' else cL; e=e+((t('A'+s)[c,2]-.142)**2).sum()*250+((t('T'+s)[c,2]-.03)**2).sum()*250
        cc=(c[1:]&c[:-1]).double()[:,None]; vf=t('A'+s)[1:,1:2]-t('A'+s)[:-1,1:2]; e=e+(vf**2*cc).sum()*600
    e=e+2000*(torch.relu(.02-X[:,[I['TR'],I['TL'],I['FR'],I['FL']],2])**2).sum()+2000*(torch.relu(.115-X[:,[I['AR'],I['AL']],2])**2).sum()
    a=X[2:]-2*X[1:-1]+X[:-2]; e=e+((a**2).sum(2)*SM).sum()*2500+(((X[1:,:,1]-X[:-1,:,1])**2).sum())*1
    # a trunk that looks short is the camera zooming, not the body tipping away: keep it upright in depth, let the zoom give
    tr=t('N')[:,1]-t('P')[:,1]; hd=t('H')[:,1]-t('N')[:,1]; e=e+60*(tr**2).sum(); hv_=t('H')-t('N'); hf=(hv_*fwd).sum(-1); e=e+500*(torch.relu(-hf)**2).sum()+300*((hd-hf*fwd[:,1])**2).sum()+300*(torch.relu(hf-.16)**2).sum()   # the head may duck forward, never tip back
    e=e+((lf[2:]-2*lf[1:-1]+lf[:-2])**2).sum()*2e4+((lf-torch.log(s0t))**2).sum()*400+((g[2:]-2*g[1:-1]+g[:-2])**2).sum()*4+((g-gyt)**2).sum()*.01
    e.backward(); opt.step()
    if it%800==0 or it==T-1: print(it,round(float(e),1),'reproj px median %.1f p95 %.1f'%(float(r.median()),float(torch.quantile(r,.95))),'bone err max %.3f'%float(((ln-bl).abs()/bl).max()),flush=True)
with torch.no_grad():
    r=(proj(X,lf,g)[kf][:,oi]-obs).norm(dim=-1).numpy(); w=np.argsort(-r.ravel())[:14]; print('worst',[(ks[i//15],J[i%15],int(r.ravel()[i])) for i in w])
np.savez('anim/work/fit.npz',X=X.detach().numpy(),f=np.exp(lf.detach().numpy())*D,g=g.detach().numpy(),fr=fr,yaw=yaw.numpy(),N=N,cR=cR.numpy(),cL=cL.numpy())

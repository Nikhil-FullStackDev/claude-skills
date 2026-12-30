"""System Python: skin weights, body bone matrices per frame, cloth simulation on bone grids -> work/rig.npz"""
import sys,numpy as np; sys.path.insert(0,'anim'); from rest import R,S; from scipy.spatial import cKDTree; from scipy.spatial.transform import Rotation as Ro; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
ms=np.load('anim/work/mesh.npz'); ft=np.load('anim/work/fit.npz'); NM=list(ft['N']); ft={k:(np.concatenate([np.repeat(ft[k][:1],62,0),ft[k]]) if k in('X','yaw','f','g','cR','cL') else ft[k]) for k in ft.files}; X=ft['X']; fr=np.arange(361); yaw=ft['yaw']; n=len(X); r=dict(R); Z=lambda row:(1518-row)*S
X=X.copy(); X[:,:,:]=X
def ray(f,j,dy): i=NM.index(j); q=X[f,i]; k=(3.5+q[1]+dy)/(3.5+q[1]); X[f,i]=[q[0]*k,q[1]+dy,.55+(q[2]-.55)*k]   # move a joint along the camera's view line: same place in the picture
def flip(f,s):      # leg towards the camera: every joint stays on its own view line, bone lengths kept, the nearer of the two solutions
    c=['Q'+s,'K'+s,'A'+s,'T'+s]; L_=[np.linalg.norm(X[f,NM.index(b)]-X[f,NM.index(a)]) for a,b in zip(c,c[1:])]; cam=np.array([0,-3.5,.55])
    for a,b,l in zip(c,c[1:],L_): p=X[f,NM.index(a)]; k=NM.index(b); d=X[f,k]-cam; d=d/np.linalg.norm(d); m=(p-cam)@d; q=l*l-((p-cam)@(p-cam)-m*m); X[f,k]=cam+d*(m-np.sqrt(max(q,0)))
# from 340 to the end the clip is a still picture (face, emblem, fists, elbow tracked: all within 2 px), but the solve wanders a little: hold the pose
X0_=X.copy(); q_=np.clip((fr-334)/7,0,1); q_=q_*q_*(3-2*q_)
for k in('f','g','yaw'): v=ft[k].astype(float).copy(); ft[k]=v+q_.reshape((n,)+(1,)*(v.ndim-1))*(v[338:345].mean(0)-v)
yaw=ft['yaw']; X=X0_+q_[:,None,None]*(X0_[338:345].mean(0)-X0_)
k_,a_,t_=[NM.index(j+'R') for j in 'KAT']; d=X[223,a_]-X[223,k_]; l=np.linalg.norm(d); e=np.array([d[0],.1*l,d[2]]); e*=l/np.linalg.norm(e); X[223,t_]+=e-d; X[223,a_]=X[223,k_]+e      # knee straightens on the way from 222 to 224
flip(224,'R')       # sweep: the leg is already coming towards the camera
import kickfix,hips; kickfix.aim(X,NM,ft['f'],ft['g']); hips.apply(X,NM); kickfix.apply(X,NM)
import stance; stance.apply(X,NM,ft['f'],ft['g'])
import calm; calm.apply(X,NM,ft); X[:62]=X[62]; [ft.__setitem__(k,np.r_[np.repeat(ft[k][62:63],62),ft[k][62:]]) for k in('f','g')]; import anatomy,settle; settle.trunk(X,NM,fr)      # the still picture before the action holds the first pose of the action, in depth too
for f_,w_ in():          # kept for clips in which shins touch
    for j_,d_ in(('KR',.03),('AR',.045),('TR',.045),('KL',-.03),('AL',-.045),('TL',-.045)): ray(f_,j_,d_*w_)
nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def fr2(a,b): x=nz(a); z=nz(np.cross(x,b)); y=np.cross(z,x); return np.stack([x,y,z],-1)       # columns
J=lambda a:X[:,NM.index(a)]
Rr={'QR':r['QR'],'QL':r['QL']}; BONES=['pelvis','spine','chest','neck','head']+[b+s for s in 'RL' for b in('uparm','forearm','hand','thigh','shin','foot')]
PAR=dict(pelvis=None,spine='pelvis',chest='spine',neck='chest',head='neck')
for s in 'RL': PAR.update({'uparm'+s:'chest','forearm'+s:'uparm'+s,'hand'+s:'forearm'+s,'thigh'+s:'pelvis','shin'+s:'thigh'+s,'foot'+s:'shin'+s})
def mean(A,B,w):  # blend of rotations
    U,_,V=np.linalg.svd(A*(1-w)+B*w); return U@V
PALM=dict(R=[(170,181,(.03,-.06,1),(-.05,-1,0))],L=[(301,310,(-.08,-.06,1),(.05,-1,0)),(220,229,(.80,-.55,-.04),(0,0,-1))])      # 220-229: palm flat on the floor   # first, last frame, finger direction, out of the palm
# height of the chest: emblem in the clip against the emblem on the model (cm along the trunk, facemarks.py), only where the chest sat too high and pushed the chin into the collar
from headfit import glide
CH=np.array([(70,0),(143,0),(149,0),(152,-2.5),(155,-1.5),(158,-3.2),(161,-4.),(164,-4.),(167,-4.),(170,-2.2),(173,0),(184,0),(187,-1),(212,-2),(215,0),(221,-2.5),(226,-1),(237,-2),(260,-1),(266,-1),(276,-3),(278,-3.5),(282,-1),(285,-1),(298,-1.7),(304,-4.),(308,-4.),(312,-3.5),(326,-2.),(338,0),(360,0)],float)
CHD=np.interp(fr,CH[:,0],CH[:,1])*.8; CHD=glide(CHD,np.ones(n),np.full(n,8.))/100
up=np.array([0,0,1.]); G={}; DBG=0
Z0={s:X[:,NM.index('A'+s),2].copy() for s in 'RL'}; UP={s:np.zeros(len(fr)) for s in 'RL'}
for _pass in range(5):
    DBG=_pass==4
    sp=nz(J('N')-J('P')); HIP0=globals().get('HIP0',nz(J('QL')-J('QR'))); hip=HIP0; sh=nz(J('SL')-J('SR'))
    F0=np.stack([np.array([1,0,0.]),np.array([0,1,0.]),up],-1)
    def body(lat,ax): z=ax; x=nz(lat-(lat*z).sum(-1,keepdims=True)*z); return np.stack([x,np.cross(z,x),z],-1)
    tl=nz(r['N']-r['P']); TILT=body(np.array([1,0,0.]),tl); Rc=body(sh,sp)@TILT.T
    wp_=np.interp(fr,[202,204,206,208,212,240,242,246,248,261,263,266,268],[.45,.45,.55,.95,.45,.45,.72,.72,.45,.45,.72,.72,.45])[:,None]; z2=nz(sp*wp_+up*(1-wp_)); Rp=body(hip,z2); import anglefix; Rc,Rp=anglefix.turn(fr,Rc,Rp); Rp=settle.smoothR(settle.hips(fr,Rp),settle.lam(fr,30,1.,.05)); Rc=settle.smoothR(settle.waist(fr,Rp,Rc),settle.lam(fr,30,.8,.08))
    HY=np.array([(78,0),(96,5),(110,6),(140,6),(147,10),(149,0),(151,12),(153,0),(155,20),(157,15),(159,5),(161,8),(163,0),(169,5),(171,10),(179,10),(182,0),(184,-60),(188,-60),(190,-38),(192,-35),(194,-55),(196,-62),(198,-95),(200,-150),(202,-185),(204,-222),(205,-285),(206,-348),(208,-344),(211,-340),(213,-345),(215,-365),(219,-358),(221,-325),(225,-315),(227,-298),(229,-230),(231,-165),(233,-60),(234,-20),(235,-2),(237,8),(239,50),(243,65),(245,80),(247,85),(251,112),(253,150),(256,190),(258,284),(259,352),(260,362),(262,383),(264,392),(266,402),(268,450),(270,520),(272,600),(274,650),(276,668),(278,690),(280,705),(282,724),(284,735),(288,725),(292,725),(294,735),(298,735),(300,720),(308,718),(312,722),(320,725),(340,726),(360,726)],float)
    HY[HY[:,0]>=229,1]+=0; hy=np.radians(np.interp(fr,HY[:,0],HY[:,1])); hy=np.convolve(np.pad(hy,2,'edge'),[.03,.14,.66,.14,.03],'valid')
    # a neck bends about 35 deg at most: keep the head inside that cone round the trunk, else the chin sinks into the collar
    tk_=nz(J('N')-J('P')); hv_=J('H')-J('N'); hl_=np.linalg.norm(hv_,axis=-1,keepdims=True); al_=(hv_*tk_).sum(-1,keepdims=True); sd_=hv_-al_*tk_; an_=np.arctan2(np.linalg.norm(sd_,axis=-1,keepdims=True),al_); lim_=np.where(an_<np.radians(30),an_,np.radians(30)+np.radians(28)*np.tanh((an_-np.radians(30))/np.radians(28))); HC=J('N')+hl_*(np.cos(lim_)*tk_+np.sin(lim_)*nz(sd_+1e-9))
    PITCH=np.radians(11); hz=nz(nz(J('H')-J('N'))*.45+sp*.35+up*.2); hz=nz(hz*np.array([1,.5,1])); lat=np.stack([np.cos(hy),np.sin(hy),0*hy],-1); Rh=body(lat,hz)@np.array([[1,0,0],[0,np.cos(PITCH),-np.sin(PITCH)],[0,np.sin(PITCH),np.cos(PITCH)]])
    if _pass==0:
        from headfit import fit as headfit
        H_=HC*.7+.3*(J('N')+np.einsum('nij,j->ni',Rc,r['H']-r['N'])); H_[:,1]+=np.einsum('nij,j->ni',Rc,np.array([0,-.035,0]))[:,1]   # a tucked chin goes forward, out of the collar
        HF=headfit(fr,ft['f'],ft['g'],H_,hy,Rh,True)
        import armsmooth; from marks import load as marks_, J as MJ_; ARMS={}      # arms: smooth motion through the marks, shoulder joint kept near the trunk
        for s in 'RL':
            Sc_=np.einsum('nij,j->ni',Rc,r['S'+s]-r['N'])+J('N')+CHD[:,None]*sp; d_=J('S'+s)-Sc_; cl_=lambda v,m:v*(m*np.tanh(np.linalg.norm(v,axis=-1,keepdims=True)/m)/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)); dp_=d_*np.array([0,1.,0]); d_=cl_(d_-dp_,.055)+cl_(dp_,.025); d_=np.pad(d_,((1,1),(0,0)),'edge'); d_=d_[:-2]*.25+d_[1:-1]*.5+d_[2:]*.25
            S_=Sc_+d_; E_,F_=armsmooth.solve(s,fr,ft['f'],ft['g'],Rc,S_,J('E'+s),J('F'+s),r,marks_(),MJ_,HF[1],PALM[s]); ARMS.update({'S'+s:S_,'E'+s:E_,'F'+s:F_})
    Rh=HF[0]
    # a neck gives about 45 deg against the chest: more than that is taken back towards the trunk
    zc_,zh_=Rc[:,:,2],Rh[:,:,2]; ax_=np.cross(zh_,zc_); sn_=np.linalg.norm(ax_,axis=-1); an_=np.arctan2(sn_,(zc_*zh_).sum(-1)); cut_=np.where(an_>np.radians(34),an_-np.radians(34)-np.radians(14)*np.tanh((an_-np.radians(34))/np.radians(14)),0); cut_=np.convolve(np.pad(cut_,2,'edge'),[.1,.2,.4,.2,.1],'valid'); Rh=Ro.from_rotvec(ax_/np.maximum(sn_,1e-9)[:,None]*cut_[:,None]).as_matrix()@Rh
    if DBG: print('NECK against chest deg max',int(np.degrees(an_).max()),'-> taken back at',[(int(fr[i]),int(np.degrees(cut_[i]))) for i in np.where(cut_>np.radians(4))[0]])
    Rs=mean(Rp,Rc,.5); Rn=mean(Rc,Rh,.5)
    def put(b,Rm,rest,pos): T=np.tile(np.eye(4),(n,1,1)); T[:,:3,:3]=Rm; T[:,:3,3]=pos-np.einsum('nij,j->ni',Rm,rest); G[b]=T
    at=lambda b,p:np.einsum('nij,j->ni',G[b][:,:3,:3],p)+G[b][:,:3,3]
    JR=dict(pelvis=r['P'],spine=np.array([0,0,Z(600)]),chest=np.array([0,.01,Z(440)]),neck=np.array([0,.01,Z(238)]),head=np.array([-.003,.01,Z(195)]))
    put('pelvis',Rp,JR['pelvis'],J('P')); put('spine',Rs,JR['spine'],at('pelvis',JR['spine'])); put('chest',Rc,r['N'],J('N')+CHD[:,None]*sp); put('neck',Rn,JR['neck'],at('chest',JR['neck'])); put('head',Rh,r['H'],HF[1])
    # a hip does not leave its socket: thigh root held within 1 cm of the pelvis, knee solved again between hip and ankle, on the side it was
    for s in 'RL':
        q_,k_,a_=[NM.index(j+s) for j in 'QKA']; S_=at('pelvis',r['Q'+s]); o_=X[:,q_]-S_; m_=np.linalg.norm(o_,axis=1,keepdims=True); l1_=np.linalg.norm(r['K'+s]-r['Q'+s]); l2_=np.linalg.norm(r['A'+s]-r['K'+s])
        Q_=S_+o_*np.minimum(1,.01/np.maximum(m_,1e-9)); e_=X[:,a_]-Q_; D_=np.linalg.norm(e_,axis=1,keepdims=True); e_/=D_; D2_=np.clip(D_,.2,(l1_+l2_)*.9995); al_2=(l1_**2-l2_**2+D2_**2)/(2*D2_); b_=X[:,k_]-Q_; b_=nz(b_-(b_*e_).sum(1,keepdims=True)*e_)
        A_=Q_+e_*D2_; X[:,NM.index('T'+s)]+=A_-X[:,a_]; X[:,a_]=A_; h_=np.sqrt(np.maximum(l1_**2-al_2**2,0)); X[:,q_]=Q_
        if _pass==0: KEEP=dict(globals().get('KEEP',{}),**{s:X[:,k_].copy()})
        c_=np.cross(e_,b_); w_=np.radians(np.arange(-120,121,4)); C_=Q_[:,None]+(e_*al_2)[:,None]+h_[:,None]*(b_[:,None]*np.cos(w_)[None,:,None]+c_[:,None]*np.sin(w_)[None,:,None])      # knee on its circle: nearest to its view line in the clip, near its old place, calm over time
        kv_=nz(KEEP[s]-np.array([0,-3.5,.55])); v_=C_-np.array([0,-3.5,.55]); of_=np.linalg.norm(v_-(v_*kv_[:,None]).sum(-1,keepdims=True)*kv_[:,None],axis=-1); un_=(of_/.02)**2+(np.linalg.norm(C_-KEEP[s][:,None],axis=-1)/.08)**2
        # inside the hip's range: knee cap turned out 50 or in 30 deg at most
        rel_=C_-Q_[:,None]; un_=un_+(np.maximum(np.abs(anatomy.turn(np.einsum('nji,nmj->nmi',Rp,nz(rel_)),np.einsum('nji,nmj->nmi',Rp,b_[:,None]*np.cos(w_)[None,:,None]+c_[:,None]*np.sin(w_)[None,:,None]),nz(r['K'+s]-r['Q'+s]),s)-10)-40,0)/10)**2*np.clip(h_/.06,0,1)**2; co_=un_[0]; bk_=np.zeros(un_.shape,int)
        for i_ in range(1,n): m2_=co_[:,None]+(np.linalg.norm(rel_[i_][None]-rel_[i_-1][:,None],axis=-1)/.12)**2; bk_[i_]=m2_.argmin(0); co_=m2_.min(0)+un_[i_]
        j_=np.zeros(n,int); j_[-1]=co_.argmin()
        for i_ in range(n-1,0,-1): j_[i_-1]=bk_[i_,j_[i_]]
        X[:,k_]=C_[np.arange(n),j_]
        if DBG: print('SOCKET',s,'was off cm max %.1f'%(m_[62:].max()*100),'ankle moved cm max %.1f'%(np.abs(D_-D2_)[62:].max()*100))
    def swing(a,b): # smallest rotation a -> b, per frame
        a,b=np.broadcast_arrays(a,b); v=np.cross(a,b); w=1+(a*b).sum(-1); K=np.zeros(v.shape[:-1]+(3,3)); K[...,0,1]=-v[...,2];K[...,0,2]=v[...,1];K[...,1,0]=v[...,2];K[...,1,2]=-v[...,0];K[...,2,0]=-v[...,1];K[...,2,1]=v[...,0]; return np.eye(3)+K+K@K/np.maximum(w,.02)[...,None,None]
    def roll(Rpar,d,d0,nr,cn,lim,tgt,wt,pull): 
        """Orientation of a bone that points along d. Its roll is chosen for the whole clip at once (Viterbi over angles, then a smooth refinement): towards the hinge
        axis tgt with weight wt, inside the joint's range, without spinning against the parent."""
        dl=np.einsum('nji,nj->ni',Rpar,d); cn=nz(np.array(cn,float)); rl=swing(np.tile(cn,(n,1)),dl)@swing(d0,cn); hl=np.einsum('nij,j->ni',rl,nz(nr-(nr@d0)*d0)); sl=np.cross(dl,hl)
        tl=np.einsum('nji,nj->ni',Rpar,tgt); ph=np.arctan2((tl*sl).sum(-1),(tl*hl).sum(-1))
        tr=np.einsum('nij,nj->ni',swing(dl[:-1],dl[1:]),hl[:-1]); de=np.r_[0,np.arctan2((tr*sl[1:]).sum(-1),(tr*hl[1:]).sum(-1))]     # drift of the twist-free frame between frames
        wr=lambda q:(q+np.pi)%(2*np.pi)-np.pi; A=np.radians(np.arange(-180,180,3)); rg=np.clip((1+dl@cn-.15)/.5,0,1)
        un=8*wt[:,None]*(1-np.cos(A[None]-ph[:,None]))+1.5*rg[:,None]*(np.maximum(np.abs(A)-np.radians(lim),0)/np.radians(25))[None]**2+pull*rg[:,None]*A[None]**2
        cost=un[0]; back=np.zeros((n,len(A)),int)
        for q in range(1,n): m=cost[:,None]+(wr(A[None]-A[:,None]-de[q])/np.radians(24))**2; back[q]=m.argmin(0); cost=m.min(0)+un[q]
        k=np.zeros(n,int); k[-1]=cost.argmin()
        for q in range(n-1,0,-1): k[q-1]=back[q,k[q]]
        x=np.r_[A[k[0]],A[k[0]]+np.cumsum(wr(np.diff(A[k])-de[1:]))]; off=np.r_[0,np.cumsum(de[1:])]                                 # roll without the drift, unwrapped
        tg=x+wr(ph-off-x); w_=wt*(np.abs(tg-x)<np.radians(40)); D1=np.diff(np.eye(n),axis=0); D2=np.diff(np.eye(n),2,axis=0)
        x=np.linalg.solve(np.diag(w_+.15)+.5*D1.T@D1+.8*D2.T@D2,w_*tg+.15*x); ang=x+off
        return fr2(d,np.einsum('nij,nj->ni',Rpar,hl*np.cos(ang)[:,None]+sl*np.sin(ang)[:,None]))@fr2(d0,nz(nr-(nr@d0)*d0)).T
    def limb(a,b,c,nr,par,names,canon,lim,lim2):
        J=lambda q:ARMS[q] if q in ARMS else X[:,NM.index(q)]
        u0,v0=nz(r[b]-r[a]),nz(r[c]-r[b]); u,v=nz(J(b)-J(a)),nz(J(c)-J(b)); cr=np.cross(u,v); bend=np.linalg.norm(cr,axis=-1)
        Ru=roll(G[par][:,:3,:3],u,u0,nr,canon,lim,cr,np.clip((bend-.12)/.5,0,1)**2,.02); put(names[0],Ru,r[a],J(a)); JR[names[0]]=r[a]
        hw=np.einsum('nij,j->ni',Ru,nr); hv=hw-(hw*v).sum(-1,keepdims=True)*v; ln=np.linalg.norm(hv,axis=-1)
        put(names[1],roll(Ru,v,v0,nr,v0,lim2,hv,ln**2*(1. if lim2<40 else .35),.1),r[b],J(b)); JR[names[1]]=r[b]
    for s in 'RL':
        limb('S'+s,'E'+s,'F'+s,np.array([-1.,0,0]),'chest',('uparm'+s,'forearm'+s),(-.25 if s=='R' else .25,-.8,-.55),85,75); limb('Q'+s,'K'+s,'A'+s,np.array([1.,0,0]),'pelvis',('thigh'+s,'shin'+s),(0,-.6,-.8),55,18)
        f,f0=nz(J('T'+s)-J('A'+s)),nz(r['T'+s]-r['A'+s]); k,k0=nz(J('A'+s)-J('K'+s)),nz(r['A'+s]-r['K'+s]); b='foot'+s; JR[b]=r['A'+s]
        c=np.maximum(ft['c'+s].astype(float),np.clip((.27-Z0[s])/.06,0,1)); c[(fr>=222)&(fr<=231)]*=0 if s=='R' else 1; c[(fr>=217)&(fr<=230)]=np.maximum(c[(fr>=217)&(fr<=230)],0 if s=='R' else 1); c=np.convolve(np.pad(c,1,'edge'),np.ones(3)/3,'valid')[:,None]                       # planted: sole flat on the ground, whatever the shin does
        c=anglefix.contact(fr,s,c); f=anglefix.foot(fr,s,f,c); f=anglefix.stand(fr,s,f)
        h=f*np.array([1,1,0]); h=nz(h)*np.hypot(*f0[:2])+np.array([0,0,f0[2]]); f=nz(f*(1-c)+h*c); f,c=anglefix.step(fr,s,f,c); k=nz(k*(1-c)-up*c); k0=nz(k0*.5-up*.5)
        # ankle: turn against the shin eased into 58 deg and smoothed over time
        Rk=G['shin'+s][:,:3,:3]; rv=Ro.from_matrix(np.einsum('nji,njk->nik',Rk,fr2(f,k)@fr2(f0,k0).T)).as_rotvec()
        # foot in the air: swing from the rest direction only. A frame built from foot + shin has no defined roll once the toes point along the shin
        fl_=np.einsum('nji,nj->ni',Rk,f); fz_=nz(np.asarray(f0,float)); ax_=np.cross(np.broadcast_to(fz_,fl_.shape),fl_); sn_=np.linalg.norm(ax_,axis=-1); sw_=ax_/np.maximum(sn_,1e-9)[:,None]*np.arctan2(sn_,fl_@fz_)[:,None]; rv=rv*c+sw_*(1-c)
        an_=np.linalg.norm(rv,axis=-1); ca_=c[:,0]; A0,A1=np.radians(42+12*(1-ca_)),np.radians(60+9*(1-ca_))   # a pointed foot in the air (kicks) may stretch further than a standing one
        nw=np.where(an_>A0,A0+(A1-A0)*np.tanh((an_-A0)/(A1-A0)),an_); rv=rv*(nw/np.maximum(an_,1e-9))[:,None]; dj_=np.degrees(np.linalg.norm(np.diff(rv,axis=0),axis=-1)); dj_=np.maximum(np.r_[0,dj_],np.r_[dj_,0]); w3=np.where((s=='R')&np.isin(fr,(206,207,208,241,242,243,262,263,264)),.25,1.)[:,None]*(np.where((fr>=184)&(fr<=280),.08,.12)+(.07+.08*np.isin(fr,(202,203,204,268,269)))*np.clip((dj_-55)/45,0,1))[:,None]; q_=np.pad(rv,((1,1),(0,0)),'edge'); rv=rv*(1-2*w3)+w3*(q_[:-2]+q_[2:])
        import boots; rv=boots.loop(fr,s,Rk,rv)
        put(b,np.einsum('nij,njk->nik',Rk,Ro.from_rotvec(rv).as_matrix()),r['A'+s],at('shin'+s,r['A'+s]))
    import handaim; handaim.apply(G,JR,fr,r,DBG)
    # keep soles out of the ground: lift the root by the deepest sole point
    sole={s:ms['Sole_'+'LR'['RL'.index(s)]] for s in 'RL'}; assert sole['R'][:,0].mean()<0<sole['L'][:,0].mean()
    lw=np.array([np.einsum('nij,mj->nmi',G['foot'+s][:,:3,:3],sole[s])[...,2].min(1)+G['foot'+s][:,2,3] for s in 'RL']); low=lw.min(0); print('lowest sole m: min %.3f max %.3f'%(low.min(),low.max()))
    if _pass<4:                                     # a sole below the ground: lift that ankle, not the body
        for q,s in enumerate('RL'):
            dz=np.maximum(-np.minimum(lw[q],1.),0); dz=np.maximum(dz,np.convolve(np.pad(dz,2,'edge'),np.ones(5)/5,'valid')); dz=np.minimum(dz,np.where((fr>=229)&(fr<=235),.22,np.where((fr>=220)&(fr<=228),.11,.07))-UP[s]); UP[s]+=dz; X[:,NM.index('A'+s),2]+=dz; X[:,NM.index('T'+s),2]+=dz; X[:,NM.index('K'+s),2]+=dz*.45
import legroll; legroll.apply(G,JR,fr); boots.final(G,JR,fr)
import depop; depop.apply(G,JR,PAR,fr)
lift=np.maximum(-low,0); lift=np.convolve(np.pad(lift,2,'edge'),np.ones(5)/5,'valid'); [g.__setitem__((slice(None),2,3),g[:,2,3]+lift) for g in {id(g):g for g in G.values()}.values()]
# planted: whenever the clip shows him standing, the lowest sole touches the floor; the ground row moves along, so the picture stays the same
gd=(fr<=237)|((fr>=250)&(fr<=257))|(fr>=271); lo2=lw.copy(); lo2=np.array([np.einsum('nij,mj->nmi',G['foot'+s][:,:3,:3],sole[s])[...,2].min(1)+G['foot'+s][:,2,3] for s in 'RL']).min(0)
dg=np.interp(fr,fr[gd],-lo2[gd]); dg=np.convolve(np.pad(dg,1,'edge'),[.2,.6,.2],'valid'); 
import airpath; dg=airpath.apply(G,JR,dg)
[g.__setitem__((slice(None),2,3),g[:,2,3]+dg) for g in {id(g):g for g in G.values()}.values()]
ft=dict(ft); ft['g']=ft['g']+ft['f']*dg/3.5; print('floor shift cm: max up %.1f down %.1f, left over at standing frames %.1f'%(dg.max()*100,dg.min()*100,np.abs(lo2+dg)[gd].max()*100))
import plant; plant.hand(G,JR,fr,ms,r); depop.apply(G,JR,PAR,fr,names=['uparmL','forearmL','handL'],rounds=8,show=False); plant.hand(G,JR,fr,ms,r); depop.apply(G,JR,PAR,fr,names=['handL'],rounds=4,show=False)
import apart; apart.apply(G,JR,fr); settle.legs(G,JR,fr); apart.apply(G,JR,fr); settle.head(G,JR,r['H'],fr); settle.clear(G,JR,fr); settle.elbows(G,JR,fr)
import walk; WALK=walk.path(G,JR,r,fr)
SC=dict(footR=legroll.size(fr)); handaim.fingers(G,JR,PAR,BONES,fr,r)
# ---------- cloth grids
ss=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
def grid(P,rows,nc):
    g=[]
    for rw in rows:
        z=Z(rw); q=P[np.abs(P[:,2]-z)<.02]; a,b=np.percentile(q[:,0],1),np.percentile(q[:,0],99)
        for i in range(nc): x=a+(b-a)*i/(nc-1); d=np.argsort(np.hypot(q[:,0]-x,(q[:,2]-z)))[:12]; g.append([x,q[d,1].mean(),z])
    return np.array(g).reshape(len(rows),nc,3)
# the clip's costume has two layers behind: a cape from the shoulders and a coat tail from the waist. The model draws them as one sheet, so the tail is a copy of its lower part, just inside it
tk_=ms['CoatBack'][:,2]<Z(604); tP_=ms['CoatBack'][tk_].astype(np.float64); zt_=Z(604); tP_[:,2]=zt_+(tP_[:,2]-zt_)*.8; tP_=tP_*np.array([.95,1,1])+np.array([0,-.022,.012])
ms={**{k:ms[k] for k in ms.files},'CoatTail':tP_.astype(np.float32)}
np.save('anim/work/ground.npy',lift+dg)      # how far the body was moved up to stand on the floor: the planted hand needs it (next run)
import os
if os.environ.get('BODY'):                  # quick look at the body only, no cloth
    b_=[b for b in BONES if b in G]; np.savez('anim/work/body.npz',bones=b_,heads=np.array([JR[b] for b in b_]),G=np.stack([G[b] for b in b_],1),f=ft['f'],g=ft['g'],fr=fr,dg=lift+dg,walk=WALK); sys.exit()
SH={'Cape':(grid(ms['CoatBack'],[262,340,430,520,620,730,850,980,1110,1240],7),'chest'),'Tail':(grid(tP_,[610,674,754,834,922,1010,1106],7),'pelvis'),'Fr':(grid(ms['CoatFront'],[604,690,790,890,990,1080],3),'pelvis'),'Si':(grid(ms['CoatRight'],[600,690,790,890,1000],2),'pelvis')}
sub=12; dt=1/24/sub; C={}
def pts(b,p,f): return G[b][f,:3,:3]@p+G[b][f,:3,3]
HB=[]                                                                       # hands and head are obstacles too
for s_ in 'RL': d_=nz(r['F'+s_]-r['E'+s_]); HB.append(('hand'+s_,np.array(r['W'+s_],float)-d_*.01,np.array(r['W'+s_],float)+d_*.10,.05))
HB.append(('head',np.array(r['H'],float)+[0,.02,-.02],np.array(r['H'],float)+[0,.02,.06],.10))
caps=[('pelvis',np.array([-.05,0,Z(640)]),np.array([.05,0,Z(640)]),.105),('chest',np.array([0,0,Z(300)]),np.array([0,0,Z(520)]),.115),('chest',np.array([-.13,0,Z(300)]),np.array([.13,0,Z(300)]),.075)]+[(b+s,a[s],c[s],rad) for s in 'RL' for b,a,c,rad in(('uparm',{q:r['S'+q] for q in 'RL'},{q:r['E'+q] for q in 'RL'},.062),('forearm',{q:r['E'+q] for q in 'RL'},{q:r['F'+q] for q in 'RL'},.055),('thigh',{q:r['Q'+q] for q in 'RL'},{q:r['K'+q] for q in 'RL'},.092),('shin',{q:r['K'+q] for q in 'RL'},{q:r['A'+q] for q in 'RL'},.065))]
from cape_marks import hems
HM=hems(fr); fo,gg=ft['f'],ft['g']; hzn=gg-fo*.55/3.5; KW={}; KL={}
def goal(nm,anc,P0,nr_,nc,f):
    """Cloth surface from its attached edge to the two hem corners seen in the clip. Depth: what is left of the length goes behind the back, what is left of the width follows the body's left"""
    top=pts(anc,P0[:nc],f) if False else np.einsum('ij,mj->mi',G[anc][f,:3,:3],P0[:nc])+G[anc][f,:3,3]; g3=P0.reshape(nr_,nc,3); Lc=np.linalg.norm(np.diff(g3[:,nc//2],axis=0),axis=1).sum(); w0=g3[-1,-1,0]-g3[-1,0,0]; tc=top.mean(0); yw_=yaw[f]; Rq_=G['pelvis'][f,:3,:3]; kp_=float(np.interp(fr[f],[257,259,274,276],[0,1,1,0]))*(nm=='Tail'); yw_=yw_+kp_*((np.arctan2(-Rq_[0,1],Rq_[1,1])-yw_+np.pi)%(2*np.pi)-np.pi); cy,sy=np.cos(yw_),np.sin(yw_); dy=.3*cy      # the tail hangs from the hips: in the last spin they lead the trunk
    fw_=float(np.interp(fr[f],[232,233,234,235,236,257,258,259,260],[0,1,1,.5,0,0,1,.5,0])) if nm!='Cape' else 0.   # frames where the cloth wraps in front of the body, as the clip shows
    for _ in range(4):
        dep=3.5+tc[1]+dy; q=[np.array([(HM[nm][f,k,0]-384)*dep/fo[f],0,.55-(HM[nm][f,k,1]-hzn[f])*dep/fo[f]]) for k in(0,1)]; m=(q[0]+q[1])/2-tc; m[1]=0; l=np.linalg.norm(m); LT=np.clip(l,.8*Lc,Lc); dy=np.sqrt(max(LT**2-l*l,.04))*np.clip(cy*2,-1,1)*.8; dy=dy*(1-fw_)-.34*fw_
    sep=q[1]-q[0]; e=np.sqrt(max(w0**2-sep@sep,0))*np.clip(sy*1.5,-1,1)*.8; k_=min(1,Lc*1.12/np.hypot(l,dy)); hc=tc+(np.array([m[0],dy,m[2]]))*k_; sep=sep+np.array([0,e,0]); wd=np.linalg.norm(sep); sep=sep*min(1,2.3*w0/wd); wd=min(wd,2.3*w0)
    u=np.linspace(-.5,.5,nc)[:,None]; hem=hc+sep*u; s=np.linspace(0,1,nr_)[:,None,None]; P=top[None]*(1-s)+hem[None]*s; bk=np.array([-sy,cy,0]); bk=bk*(1-fw_)+np.array([0,-1.6,0])*fw_; P=P+(bk*.07-np.array([0,0,.05]))*np.sin(np.pi*s)+bk*.03*np.sin(4*np.pi*(u[None]+.5))*s
    KW.setdefault(nm,np.ones(n))[f]=np.clip(wd/w0,1,2.3); KL.setdefault(nm,np.ones(n))[f]=np.clip(np.linalg.norm(hem.mean(0)-tc)/Lc,.76,1.12); P=P.reshape(-1,3)
    fl_=float(np.interp(fr[f],FL[:,0],FL[:,1],left=0,right=0)) if nm=='Tail' else 0.
    if fl_>0:
        Q=flare(top,P0,nr_,nc,f,Lc); P=P*(1-fl_)+Q*fl_; g_=P.reshape(nr_,nc,3); KW[nm][f]=np.clip(np.linalg.norm(np.diff(g_[-1],axis=0),axis=1).sum()/w0,1,2.8); KL[nm][f]=np.clip(np.linalg.norm(np.diff(g_[:,nc//2],axis=0),axis=1).sum()/Lc,.76,1.12)
    if nm=='Cape':
        P=capecurve(anc,P0,nr_,nc,f)
        P,q=wrap(P,anc,P0,nr_,nc,f)
        if q: w,Q=q; ln=np.linalg.norm(np.diff(Q[:,nc//2],axis=0),axis=1).sum(); wh=np.linalg.norm(np.diff(Q[-1],axis=0),axis=1).sum(); KL[nm][f]=KL[nm][f]*(1-w)+w*np.clip(ln/Lc,.76,1.15); KW[nm][f]=KW[nm][f]*(1-w)+w*np.clip(wh/w0,1,2.3)
    return P
# landing out of the last spin: the coat tail flies out like a skirt round the hips. frame, how much, lag behind the back (deg), angle covered at the hem (deg), how far it stands off (deg from hanging)
FL=np.array([(266,0,10,70,40),(267,.35,20,90,48),(268,.75,30,115,56),(269,1,38,140,62),(270,1,40,155,64),(271,1,36,150,62),(272,.9,26,130,60),(273,.6,14,105,58),(274,.25,8,85,55),(275,0,0,70,50)],float)
def flare(top,P0,nr_,nc,f,Lc):
    lag,span,off=[np.radians(np.interp(fr[f],FL[:,0],FL[:,k])) for k in(2,3,4)]; Rp_=G['pelvis'][f,:3,:3]; ax=nz(Rp_[:,2]*.5+np.array([0,0,.5])); bk=Rp_[:,1]; bk=nz(bk-(bk@ax)*ax); sd=np.cross(ax,bk); c=pts('pelvis',np.array([0,0,Z(610)]),f)
    e=top-c; h0=e@ax; a0=np.arctan2(e@sd,e@bk); r0=np.hypot(e@sd,e@bk); s=np.linspace(0,1,nr_)[:,None]; u=np.linspace(-.5,.5,nc)[None,:]; sg=np.sign(a0[-1]-a0[0]); b=ss(np.minimum(s/.55,1)); th=a0[None]*(1-b)+(sg*span*u-lag*s)*b
    o=off*ss(np.minimum(s*2.2,1))**.7; st=Lc/(nr_-1); r=r0[None]+np.cumsum(np.r_[np.zeros((1,1)),np.sin(o[1:])*st],0); z=h0[None]-np.cumsum(np.r_[np.zeros((1,1)),np.cos(o[1:])*st],0)+.035*s*np.sin(5*np.pi*u+fr[f]*.9); r=r*(1+.05*s*np.cos(6*np.pi*u))
    return (c+ax*z[...,None]+bk*(r*np.cos(th))[...,None]+sd*(r*np.sin(th))[...,None]).reshape(-1,3)
# spins: the cape lags behind the turn and winds round the trunk. frame, how much, lag of the hem behind the back (deg), angle covered at the hem (deg), hem radius m, hem drop m
WR=np.array([(232,0,90,120,.6,.60),(233,1,125,240,.42,.62),(234,1,130,250,.42,.62),(235,.8,110,185,.45,.58),(236,.3,70,130,.55,.6),(237,0,50,110,.6,.6),
             (255,0,30,120,.6,.35),(256,.5,55,130,.62,.40),(257,1,90,190,.58,.50),(258,1,115,215,.45,.58),(259,.8,115,190,.45,.62),(260,.4,95,150,.48,.62),(261,0,80,130,.5,.6)],float)
def wrap(P,anc,P0,nr_,nc,f):
    w,lag,span,rad,drop=[np.interp(fr[f],WR[:,0],WR[:,k],left=0,right=0) for k in range(1,6)]
    if w<=0: return P,None
    top=np.einsum('ij,mj->mi',G[anc][f,:3,:3],P0[:nc])+G[anc][f,:3,3]; ch,pe=G['chest'][f],G['pelvis'][f]; a0=ch[:3,:3]@np.array([0,.0,Z(300)])+ch[:3,3]; a1=pe[:3,:3]@np.array([0,0,Z(640)])+pe[:3,3]; ax=nz(a1-a0)
    bk=ch[:3,:3]@np.array([0,1,0.]); bk=nz(bk-(bk@ax)*ax); sd=np.cross(-ax,bk)                       # back, and the side a positive turn moves towards
    u=np.linspace(-.5,.5,nc)[None,:]; s=np.linspace(0,1,nr_)[:,None]; th=np.radians(-lag*s**.8+(110+(span-110)*s**.55)*u); ru=(.19+(rad-.19)*s**.6)*(1+.12*np.sin(7*np.pi*(u+.5))*s); z=drop*(s**.9)*(1+.10*np.cos(5*np.pi*u))
    # the wound cloth lies round whatever is inside it: its radius grows where a limb is
    pt_=[]; 
    for b_,p_,q_,r_ in caps+HB[:2]:
        A_,B_=pts(b_,p_,f),pts(b_,q_,f)
        for t_ in np.linspace(0,1,7): c_=A_*(1-t_)+B_*t_-a0; h_=c_@ax; e_=c_-h_*ax; pt_.append((np.arctan2(e_@sd,e_@bk),np.linalg.norm(e_)+r_+.03,h_,r_))
    pt_=np.array(pt_); pt_=pt_[pt_[:,1]<.72]; da_=np.abs((th[...,None]-pt_[:,0]+np.pi)%(2*np.pi)-np.pi)*np.maximum(pt_[:,1],.15); dz_=np.abs(np.broadcast_to(z,th.shape)[...,None]-pt_[:,2]); nr2=np.sqrt(da_**2+dz_**2)
    ex_=np.where(nr2<pt_[:,3]+.12,pt_[:,1],0).max(-1); ru=np.maximum(ru,ex_)
    for _ in range(3): g_=np.pad(ru,1,'edge'); ru=np.maximum(ru*.4+(g_[:-2,1:-1]+g_[2:,1:-1]+g_[1:-1,:-2]+g_[1:-1,2:])*.15,ex_)
    Q=a0+ax*z[...,None]+bk*(ru*np.cos(th))[...,None]+sd*(ru*np.sin(th))[...,None]; b=ss(s/.6)[...,None]; Q=top[None]*(1-b)+Q*b
    return P*(1-w)+Q.reshape(-1,3)*w,(w,Q)
import cape_shape
def lift_(uv,y,f): d=3.5+y; return np.array([(uv[0]-384)*d/fo[f],y,.55-(uv[1]-hzn[f])*d/fo[f]])       # picture point at depth y -> space
def capecurve(anc,P0,nr_,nc,f):
    """Cape surface between two curved side edges (cape_shape.py). Length that the picture does not show goes behind the back; width that it does not show follows the body's left. A ripple runs from the collar to the hem"""
    g3=P0.reshape(nr_,nc,3); Lc=np.linalg.norm(np.diff(g3[:,nc//2],axis=0),axis=1).sum(); w0=g3[-1,-1,0]-g3[-1,0,0]; top=np.einsum('ij,mj->mi',G[anc][f,:3,:3],P0[:nc])+G[anc][f,:3,3]; tc=top.mean(0); cy,sy=np.cos(yaw[f]),np.sin(yaw[f]); dy=.3*cy
    s=np.linspace(0,1,nr_)[:,None,None]; u=np.linspace(-.5,.5,nc)[None,:,None]
    for _ in range(5):
        m=[lift_(CM[f,k],tc[1]+.62*dy,f) for k in(0,1)]; q=[lift_(CE[f,k],tc[1]+dy,f) for k in(0,1)]; a=(m[0]+m[1])/2-tc; b=(q[0]+q[1]-m[0]-m[1])/2; a[1]=b[1]=0; l=np.linalg.norm(a)+np.linalg.norm(b); dy=np.sqrt(max(Lc**2-min(l,.97*Lc)**2,.03))*np.clip(cy*2,-1,1)*.8
    for v,r_ in((m,.7),(q,1.)): d=v[1]-v[0]; e=np.sqrt(max((w0*r_)**2-d@d,0))*np.clip(sy*1.5,-1,1)*.8; v[0]=v[0]-np.array([0,e/2,0]); v[1]=v[1]+np.array([0,e/2,0])
    wd=[np.linalg.norm(v[1]-v[0]) for v in(m,q)]
    wx=float(np.interp(fr[f],[262,266,277,281],[0,1,1,0])); 
    for v,w_,r_ in((m,wd[0],1.8+.6*wx),(q,wd[1],2.3+.8*wx)):
        c=(v[0]+v[1])/2; k=min(1,r_*w0/max(w_,1e-6)); v[0]=c+(v[0]-c)*k; v[1]=c+(v[1]-c)*k
    M=m[0]*(.5-u[0])+m[1]*(.5+u[0]); Q=q[0]*(.5-u[0])+q[1]*(.5+u[0]); C_=2*M-(top+Q)/2; P=top[None]*(1-s)**2+2*C_[None]*s*(1-s)+Q[None]*s**2
    du=np.gradient(P,axis=1); dv=np.gradient(P,axis=0); nn=nz(np.cross(du,dv)); t=fr[f]/24; am=.012+.022*np.clip(SPD[f],0,1)
    P=P+nn*(np.sin(4*np.pi*(u+.5)+.8*np.sin(2*np.pi*t*.55))*.028*s**.8+am*s**1.2*np.sin(2*np.pi*(1.15*s-1.5*t)+3.5*u))
    ln=np.linalg.norm(np.diff(P,axis=0),axis=-1).sum(0); k=np.minimum(1,1.1*Lc/ln)[None,:,None]; P=top[None]+(P-top[None])*k; ln=np.linalg.norm(np.diff(P,axis=0),axis=-1).sum(0)
    KW.setdefault('Cape',np.ones(n))[f]=np.clip(np.linalg.norm(P[-1,-1]-P[-1,0])/w0,1,3.1); KL.setdefault('Cape',np.ones(n))[f]=np.clip(ln.mean()/Lc,.76,1.12); return P.reshape(-1,3)
_P=SH['Cape'][0][0][[0,-1]]; _w=np.einsum('nij,kj->nki',G['chest'][:,:3,:3],_P)+G['chest'][:,None,:3,3]; _d=3.5+_w[...,1]; CM,CE=cape_shape.tracks(fr,np.stack([384+fo[:,None]*_w[...,0]/_d,hzn[:,None]-fo[:,None]*(_w[...,2]-.55)/_d],-1))
_v=np.linalg.norm(np.gradient(CE.mean(1)/fo[:,None]*3.5,axis=0),axis=1)*24; SPD=np.convolve(np.pad(_v,4,'edge'),np.ones(9)/9,'valid')/3.
from clothpush import Push
rng=np.random.default_rng(3)
for nm,(g,anc) in SH.items():
    nr_,nc=g.shape[:2]; P0=g.reshape(-1,3); I=np.arange(nr_*nc).reshape(nr_,nc); con=[]
    for (a,b,k) in((I[:-1],I[1:],1.),(I[:,:-1],I[:,1:],.9),(I[:-1,:-1],I[1:,1:],.35),(I[:-1,1:],I[1:,:-1],.35),(I[:-2],I[2:],.12)): con+=[(i,j,k) for i,j in zip(a.ravel(),b.ravel())]
    con=np.array(con); ci,cj,ck=con[:,0].astype(int),con[:,1].astype(int),con[:,2]; L0=np.linalg.norm(P0[ci]-P0[cj],axis=1); rowi=np.arange(len(P0))//nc; bk2=nm in('Cape','Tail'); hz_=(rowi[ci]==rowi[cj]); L00=L0; KG=((400 if bk2 else 170)*np.linspace(0,1,nr_)**.7).repeat(nc)[:,None]; cnt=np.bincount(np.r_[ci,cj],minlength=len(P0))[:,None]
    pin=np.zeros(len(P0)); pin[I[0]]=1; soft=np.zeros(len(P0)); soft[I[1]]=.35; 
    if nm=='Cape': soft[I[2]]=.06
    GL=[goal(nm,anc,P0,nr_,nc,f) for f in range(n)] if bk2 else None
    if bk2: KW[nm]=np.convolve(np.pad(KW[nm],1,'edge'),[.25,.5,.25],'valid'); KL[nm]=np.convolve(np.pad(KL[nm],1,'edge'),[.25,.5,.25],'valid')
    use=[c for c in caps+HB if not(nm in('Fr','Si') and c[0] in('chest','head')) and not(nm=='Tail' and c[0]=='head')]; cut=lambda c:c[1]+(c[2]-c[1])*.3 if c[0][:-1]=='uparm' else c[1]
    CA=np.stack([np.einsum('nij,j->ni',G[c[0]][:,:3,:3],cut(c))+G[c[0]][:,:3,3] for c in use],1); CB=np.stack([np.einsum('nij,j->ni',G[c[0]][:,:3,:3],c[2])+G[c[0]][:,:3,3] for c in use],1); CR=np.array([c[3] for c in use]); PU=Push(nr_,nc,1 if bk2 else -1,deep=.09 if bk2 else .03)
    pull=None
    if bk2:      # the solver lags behind fast turns: every substep draws the free part towards the hem seen in the clip, before the body pushes it away
        wt=np.linspace(0,1,nr_).repeat(nc)**1.2; amt=(.7 if nm=='Cape' else .6*np.interp(fr,[140,150,182,188,284,296,322,334],[0,.5,.5,1,1,.5,.5,0]))*np.ones(n); wr_=np.interp(fr,WR[:,0],WR[:,1],left=0,right=0) if nm=='Cape' else np.zeros(n); pull=1-(1-np.clip(amt[:,None]*wt[None]*(1-wr_[:,None])+.75*wr_[:,None]*np.minimum(rowi/4,1)[None],0,.95))**(1/sub)
    A=lambda f:np.einsum('ij,mj->mi',G[anc][f,:3,:3],P0)+G[anc][f,:3,3]; p=A(0); v=0*p; out=np.zeros((n,len(P0),3)); im=1/np.where(pin>0,1e9,1.); im=im[:,None]
    ex=.012 if nm=='Cape' else .02
    def hold(p,L0,k):          # keep the length of the threads
        for _ in range(k):
            d=p[cj]-p[ci]; l=np.linalg.norm(d,axis=1); wi,wj=im[ci,0],im[cj,0]; co=(ck*(l-L0)/np.maximum(l,1e-6)/np.maximum(wi+wj,1e-9))[:,None]*d; q=np.zeros_like(p); np.add.at(q,ci,co*wi[:,None]); np.add.at(q,cj,-co*wj[:,None]); p=p+q/cnt*2.6
        return p
    LL=np.zeros((n,len(ci)))
    RM=np.array([0,.13,.30,.50]+[9.]*nr_)[:nr_].repeat(nc)[:,None]
    def rein(p,t):             # the top rows of the cape hang from the shoulders: they may swing, but never leave the back far enough to land over the head
        if nm!='Cape': return p
        d=p-t; l=np.linalg.norm(d,axis=1,keepdims=True); return np.where(l>RM,t+d*RM/np.maximum(l,1e-9),p)
    for f in range(-30,n):
        f1=max(f,0); f0=max(f-1,0)
        def gl(f):
            if bk2: return GL[f]
            w=np.linspace(0,.38,nr_).repeat(nc)[:,None]; t_='thighR' if nm=='Fr' else 'thighL'; a_=A(f); h_=a_*1.; m0=a_.reshape(nr_,nc,3)[0].mean(0); return a_*(1-w)+w*(np.einsum('ij,mj->mi',G[t_][f,:3,:3],P0)+G[t_][f,:3,3])
        g0_,g1_=gl(f0),gl(f1); sp_f=fr[f1]; L0=L00*np.where(hz_,1+(KW[nm][f1]-1)*rowi[ci]/(nr_-1),KL[nm][f1]*(1+.2*(KW[nm][f1]-1))) if bk2 else L00; kf=1+6*np.interp(sp_f,[140,150,182,190,282,296,320,330],[0,.35,.35,1,1,.35,.35,0]) if bk2 else 1+2.5*np.interp(sp_f,[184,190,282,296],[0,1,1,0])
        for s in range(sub):
            t=(s+1)/sub; tgt=A(f0)*(1-t)+A(f1)*t; tm=(f+t)/24; wind=np.array([-.55-.35*np.sin(tm*2.1),.25,.1*np.sin(tm*3.3)])*np.linspace(.2,1,nr_).repeat(nc)[:,None]
            v+=dt*(np.array([0,0,-7.5])*(1-.8*(kf>1.2)*bk2)-4.*(v-wind*1.2*(1-.8*(kf>1.2)*bk2)-(g1_-g0_)*24*(1. if bk2 else .8))+KG*kf*(g0_*(1-t)+g1_*t-p)); v*=.9995; old=p.copy(); p=p+dt*v
            p=np.where(pin[:,None]>0,tgt,p+(tgt-p)*soft[:,None]*.12)
            if pull is not None: p=p+(g0_*(1-t)+g1_*t-p)*(pull[f1]*(1-pin))[:,None]
            p=rein(hold(p,L0,6),tgt)
            for _ in range(2): p=PU(p,CA[f0]*(1-t)+CA[f1]*t,CB[f0]*(1-t)+CB[f1]*t,CR+ex); p=hold(p,L0,2)
            p=PU(p,CA[f0]*(1-t)+CA[f1]*t,CB[f0]*(1-t)+CB[f1]*t,CR+ex,1 if s%2 else 2)
            p[:,2]=np.maximum(p[:,2],.015); v=(p-old)/dt; sp_=np.linalg.norm(v,axis=1,keepdims=True); v*=np.minimum(1,(24 if bk2 else 9)/np.maximum(sp_,1e-6))
        if f>=0: out[f]=p; LL[f]=L0
    if not bk2:                                         # loose panels on the thigh: the swing eases into 48 deg off the thigh's own line, the width stays across the thigh, and the cloth keeps its length, so a panel never flips up like a flag
        O=out.reshape(n,nr_,nc,3).copy(); tb_='thighR' if nm=='Fr' else 'thighL'; Q=(np.einsum('nij,mj->nmi',G[tb_][:,:3,:3],P0)+G[tb_][:,None,:3,3]).reshape(n,nr_,nc,3); l0=np.linalg.norm(np.diff(P0.reshape(nr_,nc,3),axis=0),axis=-1); D=np.diff(O,axis=1); E_=nz(np.diff(Q,axis=1))
        for i in range(nr_-1):
            d=D[:,i]; l=np.linalg.norm(d,axis=-1); u=d/np.maximum(l,1e-9)[...,None]; e=E_[:,i]; c_=np.clip((u*e).sum(-1),-1,1); a_=np.arccos(c_); hk=np.clip((E_[:,:,:,2].mean((1,2))+.25)/.4,0,1)[:,None]; lm=np.radians(20-17*hk); b_=np.where(a_>lm,lm+np.radians(28-22*hk)*np.tanh((a_-lm)/np.radians(45)),a_)
            sd_=nz(u-c_[...,None]*e+1e-9); q=O[:,i]+(e*np.cos(b_)[...,None]+sd_*np.sin(b_)[...,None])*np.clip(l,.9*l0[i],1.12*l0[i])[...,None]
            sg=(Q[:,i+1]-Q[:,i+1].mean(1,keepdims=True)); m_=q.mean(1,keepdims=True); ws_=.65*min((i+1)/3,1); q=m_+(q-m_)*(1-ws_)+sg*ws_*(1-.45*hk[...,None])
            for b,a0,b0,rad in caps:
                if b[:-1] in('uparm','forearm'): continue
                A_=(np.einsum('nij,j->ni',G[b][:,:3,:3],a0)+G[b][:,:3,3])[:,None]; ab=(np.einsum('nij,j->ni',G[b][:,:3,:3],b0)+G[b][:,:3,3])[:,None]-A_; t=np.clip(((q-A_)*ab).sum(-1)/(ab*ab).sum(-1),0,1)[...,None]; d_=q-A_-t*ab; ll=np.linalg.norm(d_,axis=-1,keepdims=True); rx=rad+ex*(1-.6*hk[...,None]); q=np.where((ll<rx)&(i>0),A_+t*ab+d_/np.maximum(ll,1e-6)*rx,q)
            O[:,i+1]=q
        # leg raised high: the panel does not stand up along the thigh. It slips to the inner side and hangs down beside the leg, as in the clip
        up_=np.clip((E_[:,:,:,2].mean((1,2))+.38)/.28,0,1); up_=up_*up_*(3-2*up_); up_=np.convolve(np.pad(up_,1,'edge'),[.25,.5,.25],'valid'); sg_=1 if nm=='Fr' else -1; Rp_=G['pelvis'][:,:3,:3]; ix_=Rp_[:,:,0]*sg_; fw2=-Rp_[:,:,1]
        T0=O[:,0]; cT=T0.mean(1,keepdims=True); L_=np.r_[0,np.cumsum(l0.mean(1))]; sway=.10*np.sin(2*np.pi*(fr/24*1.4))
        for i in range(1,nr_):
            dn_=nz(np.array([0,0,-1.])[None]+Rp_[:,:,2]*-.5+ix_*.10+fw2*(.12 if nm=='Fr' else 0.)+ix_*(sway*i/nr_)[:,None]); c_=cT[:,0]+dn_*L_[i]+ix_*(.17*min(i/2,1)); H_=c_[:,None]+(T0-cT)*(1+.05*i); O[:,i]=O[:,i]*(1-up_)[:,None,None]+H_*up_[:,None,None]
        out=O.reshape(n,-1,3); out[...,2]=np.maximum(out[...,2],.015)
    if nm=='Tail':      # a sheet that leaves its place for one frame and comes back is a slip of the solver: middle of its neighbours, seen from the hips
        A_=G[anc]; lc_=np.einsum('nji,nmj->nmi',A_[:,:3,:3],out-A_[:,None,:3,3]); mi_=(lc_[:-2]+lc_[2:])/2; dv_=np.percentile(np.linalg.norm(lc_[1:-1]-mi_,axis=-1),85,axis=1); gp_=np.percentile(np.linalg.norm(lc_[2:]-lc_[:-2],axis=-1),85,axis=1)
        for f in np.nonzero((dv_>.25)&(dv_>.8*gp_))[0]+1: print('CLOTH flip taken out at',int(fr[f]),'cm',round(100*dv_[f-1])); out[f]=np.einsum('ij,mj->mi',A_[f,:3,:3],mi_[f-1])+A_[f,:3,3]
    out=out*1.; pd=np.concatenate([out[:1],out,out[-1:]]); out=np.where(pin[None,:,None]>0,out,pd[:-2]*.17+pd[1:-1]*.66+pd[2:]*.17)
    if nm=='Cape':     # fastest turns (over 90 deg a frame): the target surface itself, the simulation cannot follow it
        wb=np.interp(fr,[230,231,232,233,234,235,236,237, 253,254,255,256,259,260,261],[0,.5,.9,1,1,.9,.5,0, 0,.5,.9,.95,.95,.5,0],left=0,right=0)[:,None]*np.minimum(rowi[None]/np.interp(fr,[231,232,234,235],[3,1,1,3])[:,None],1); out=out*(1-wb[...,None])+np.array(GL)*wb[...,None]
        for f in np.nonzero(wb.max(1)>0)[0]: out[f]=hold(out[f],np.maximum(LL[f],0),12)
    if nm=='Tail':     # flying out in the last landing: the drawn shape itself
        wb=np.interp(fr,FL[:,0],np.minimum(FL[:,1]*1.1,1),left=0,right=0)[:,None]*np.minimum(rowi/2,1)[None]; out=out*(1-wb[...,None])+np.array(GL)*wb[...,None]
        for f in np.nonzero(wb.max(1)>0)[0]: out[f]=hold(out[f],np.maximum(LL[f],0),8)
    PF=Push(nr_,nc,1 if bk2 else -1,deep=.15 if bk2 else .04,cap=.05)
    for f in range(n):
        for _ in range(16): out[f]=hold(PF(rein(out[f],A(f)) if _<12 else out[f],CA[f],CB[f],CR+ex*.6),np.maximum(LL[f],0),1 if bk2 else 2)
        out[f]=PF(out[f],CA[f],CB[f],CR+ex*.6,3); out[f][:,2]=np.maximum(out[f][:,2],.015)      # smoothing may cut a corner: clear the body once more
    def frames(Q): Q=Q.reshape(Q.shape[:-2]+(nr_,nc,3)); du=nz(np.gradient(Q,axis=-2)); dv=np.gradient(Q,axis=-3); w=nz(np.cross(du,dv)); return np.stack([du,np.cross(w,du),w],-1).reshape(Q.shape[:-3]+(nr_*nc,3,3))
    Fp,Fr_=frames(out),frames(P0)
    for i in range(len(P0)): b=f'{nm}_{i//nc}_{i%nc}'; BONES.append(b); PAR[b]=anc; put(b,Fp[:,i]@Fr_[i].T,P0[i],out[:,i]); JR[b]=P0[i]
    q_=np.linalg.norm(out[:,ci[ck>.8]]-out[:,cj[ck>.8]],axis=-1)/np.maximum(LL[:,ck>.8],1e-6); q_=q_.max(1); print(nm,'over its allowed length: ',[(int(f),round(float(q_[f]),1)) for f in np.argsort(-q_)[:14]])
    C[nm]=(P0,nr_,nc); print(nm,len(P0),'max stretch %.2f'%(np.linalg.norm(out[:,ci[ck>.8]]-out[:,cj[ck>.8]],axis=-1)/L00[ck>.8]).max(),flush=True)
# ---------- ribbon: long thin band tied at the back of the collar. Its line comes from the clip (ribbon_marks.py), its slack goes behind the body, a travelling wave keeps it alive
from ribbon_marks import track
NR,RL,RW=16,1.12,.084; r0=np.array([.012,.112,1.578]); t_=np.linspace(0,1,NR); q0=np.stack([0*t_+r0[0],r0[1]+.15*np.minimum(t_*3,1),r0[2]-RL*t_],1); P0=np.stack([q0-[RW/2,0,0],q0+[RW/2,0,0]],1).reshape(-1,3)
root=np.einsum('nij,j->ni',G['chest'][:,:3,:3],r0)+G['chest'][:,:3,3]; bkv=np.einsum('nij,j->ni',G['chest'][:,:3,:3],np.array([0,1.,0])); hz2=ft['g']-ft['f']*.55/3.5; dr=3.5+root[:,1]; ruv=np.stack([384+ft['f']*root[:,0]/dr,hz2-ft['f']*(root[:,2]-.55)/dr],1); mk=track(fr,ruv)
cen=np.zeros((n,NR,3)); wid=np.zeros((n,NR,3))
for f in range(n):
    d3=[]; pv=root[f]
    for k,part in((0,.5),(1,.5)):
        need=RL*part; y=pv[1]
        for _ in range(4):
            dp=3.5+y; p=np.array([(mk[f,k,0]-384)*dp/ft['f'][f],y,.55-(mk[f,k,1]-hz2[f])*dp/ft['f'][f]]); l=np.hypot(p[0]-pv[0],p[2]-pv[2]); y=pv[1]+np.sqrt(max(need**2-l*l,.0))*np.clip(bkv[f,1]*2.5,-1,1)*(.62 if k==0 else .25)
        d3.append(p); pv=p
    m,e=d3; c=2*m-(root[f]+e)/2; tt=np.linspace(0,1,80)[:,None]; B=root[f]*(1-tt)**2+2*c*tt*(1-tt)+e*tt**2; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(B,axis=0),axis=1))]; q=np.stack([np.interp(t_*L[-1],L,B[:,a]) for a in range(3)],1)
    tg=nz(np.gradient(q,axis=0)); vw=nz(q-np.array([0,-3.5,.55])); sdv=nz(np.cross(tg,vw)+1e-6*np.array([1.,0,0])); ph=2*np.pi*(1.35*t_-fr[f]/24*1.6); q=q+sdv*(.035*np.sin(ph)*t_)[:,None]+vw*(.03*np.cos(ph)*t_)[:,None]; a=.75*np.sin(ph*.8+.6)*ss(t_*3); cen[f]=q; wid[f]=sdv*np.cos(a)[:,None]+vw*np.sin(a)[:,None]
for f in range(1,n):                                              # keep the same side out from frame to frame
    if (wid[f]*wid[f-1]).sum()<0: wid[f]*=-1
wid[:,0]=np.einsum('nij,j->ni',G['chest'][:,:3,:3],np.array([1.,0,0])); wid[:,1]=wid[:,0]*np.where((wid[:,0]*wid[:,1]).sum(-1,keepdims=True)<0,-1,1)*.6+wid[:,1]*.4
for k in range(1,NR):                                             # no half turns along the band
    fl=(wid[:,k]*wid[:,k-1]).sum(-1)<-.2; wid[fl,k:]*=-1
sm=lambda Q:(lambda p:p[:-2]*.2+p[1:-1]*.6+p[2:]*.2)(np.concatenate([Q[:1],Q,Q[-1:]])); cen[:,1:]=sm(cen)[:,1:]; wid=nz(sm(wid))
for b,a0,b0,rad in caps+HB[:2]:                                          # stay outside the body
    A_=np.einsum('nij,j->ni',G[b][:,:3,:3],a0)+G[b][:,:3,3]; B_=np.einsum('nij,j->ni',G[b][:,:3,:3],b0)+G[b][:,:3,3]; ab=B_-A_
    for k in range(2,NR): u=np.clip(((cen[:,k]-A_)*ab).sum(-1)/(ab*ab).sum(-1),0,1)[:,None]; d=cen[:,k]-A_-u*ab; l=np.linalg.norm(d,axis=1,keepdims=True); cen[:,k]=np.where(l<rad+.03,A_+u*ab+d/np.maximum(l,1e-6)*(rad+.03),cen[:,k])
cen[...,2]=np.maximum(cen[...,2],.03); out=np.stack([cen-wid*RW/2,cen+wid*RW/2],2).reshape(n,-1,3); nr_,nc=NR,2
Fp,Fr_=frames(out),frames(P0)
for i in range(len(P0)): b=f'Rib_{i//2}_{i%2}'; BONES.append(b); PAR[b]='chest'; put(b,Fp[:,i]@Fr_[i].T,P0[i],out[:,i]); JR[b]=P0[i]
C['Rib']=(P0,NR,2); ln=np.linalg.norm(np.diff(cen,axis=1),axis=-1).sum(1); print('ribbon length m: median %.2f min %.2f max %.2f'%(np.median(ln),ln.min(),ln.max()))
# its mesh: a double band, pointed at the end
MU,MV=90,5; RP=[]; RF=[]
for sd_ in(0,1):
    for i in range(MU+1):
        v=i/MU; y=np.interp(v,t_,q0[:,1]); hw=RW/2*(1-.25*v)*(1 if v<.9 else (1-v)/.1*.93+.07)
        for j in range(MV): x=(j/(MV-1)*2-1)*hw; RP.append((r0[0]+x,y+(.0022 if sd_ else -.0022)*(1-abs(j/(MV-1)*2-1)**4),r0[2]-RL*v))
for sd_ in(0,1):
    o=sd_*(MU+1)*MV
    for i in range(MU):
        for j in range(MV-1): q=[o+i*MV+j,o+i*MV+j+1,o+(i+1)*MV+j+1,o+(i+1)*MV+j]; RF.append(q[::-1] if sd_==0 else q)
RP=np.array(RP,np.float32); RF=np.array(RF); ms['Ribbon']=RP
# ---------- collar and neck band: shaped after the clip, foot on the chest, upper edge going along with the head (collar.py)
import collar as CO
cP,cF,cM,cW=CO.collar(); gP,gF,gM,gW=CO.guard(); ms['Collar']=cP.astype(np.float32); ms['NeckGuard']=gP.astype(np.float32)
BONES.append('collar'); PAR['collar']='chest'; G['collar']=G['chest'].copy(); JR['collar']=np.array([0,.01,1.56])      # the collar is cloth sewn to the coat: it stays with the chest, whatever the head does
# ---------- weights
def W(P,**k): M=np.zeros((len(P),len(BONES)),np.float32); [M.__setitem__((slice(None),BONES.index(b)),v) for b,v in k.items()]; return M
def split(P,j,ax,rad): return ss(((P-j)@nz(ax)+rad)/(2*rad))
def trunk(P): z=P[:,2]; a=ss((z-Z(690))/(Z(560)-Z(690))); b=ss((z-Z(560))/(Z(400)-Z(560))); return W(P,pelvis=1-a,spine=a*(1-b),chest=a*b)
def arm(P,s): a=split(P,r['S'+s]+np.array([0,0,.0]),r['E'+s]-r['S'+s]+np.array([(-1 if s=='R' else 1)*.25,0,0]),.07); e=split(P,r['E'+s],r['F'+s]-r['S'+s],.055); return W(P,**{'chest':1-a,'uparm'+s:a*(1-e),'forearm'+s:a*e})
def leg(P):
    m=ss((P[:,0]-.002+.03)/.06); M=0
    for s,w in(('R',1-m),('L',m)): h=split(P,r['Q'+s]-np.array([0,0,.05]),r['K'+s]-r['Q'+s],.10); k=split(P,r['K'+s],r['A'+s]-r['Q'+s],.065); M=M+W(P,**{'pelvis':w*(1-h),'thigh'+s:w*h*(1-k),'shin'+s:w*h*k})
    return M
def low_(P,s): k=split(P,r['A'+s]+np.array([0,0,.01]),np.array([0,0,-1.]),.035); return W(P,**{'shin'+s:1-k,'foot'+s:k})
def cloth(P,nm):
    P0,nr_,nc=C[nm]; g=P0.reshape(nr_,nc,3); zr=g[:,0,2]; v=np.interp(-P[:,2],-zr,np.arange(nr_)); i=np.minimum(v.astype(int),nr_-2); fv=v-i; M=np.zeros((len(P),len(BONES)),np.float32); ix=np.arange(len(P))
    for ii,wv in((i,1-fv),(i+1,fv)): x0,x1=g[ii,0,0],g[ii,-1,0]; u=np.clip((P[:,0]-x0)/(x1-x0),0,1)*(nc-1); j=np.minimum(u.astype(int),nc-2); fu=u-j; o=BONES.index(nm+'_0_0'); M[ix,o+ii*nc+j]+=wv*(1-fu); M[ix,o+ii*nc+j+1]+=wv*fu
    return M
w={}
for k in ms:
    if k[:2]=='E_': continue
    P=ms[k].astype(float); b=k.split('_')[0]; s=k[-1]
    if b in('Torso','Belt1','Belt2'): w[k]=trunk(P)
    elif b in('Sash','Strap'): w[k]=trunk(P)
    elif b in('Collar','NeckGuard'): t=gW*.8; w[k]=W(P,collar=np.ones(len(P))) if b=='Collar' else W(P,chest=1-t,neck=t)
    elif b=='Neck': a=ss((P[:,2]-Z(245))/(Z(195)-Z(245))); c=ss((P[:,2]-1.47)/.07); w[k]=W(P,chest=1-c,neck=c*(1-a),head=a)
    elif b in('Head','Hair','HairCap','Strand','Ear'): w[k]=W(P,head=1.)
    elif b in('Arm','Hand','Boot','Shoe','Sole'): t='R' if s=='L' and b in('Arm','Hand') or False else s; sd='R' if P[:,0].mean()<0 else 'L'; w[k]=arm(P,sd) if b=='Arm' else W(P,**{'hand'+sd:1.}) if b=='Hand' else low_(P,sd) if b=='Boot' else W(P,**{'foot'+sd:1.})
    elif b=='Pants': w[k]=leg(P)
    elif b=='CoatBack': w[k]=cloth(P,'Cape')
    elif b=='CoatTail': w[k]=cloth(P,'Tail')
    elif b=='CoatFront': w[k]=cloth(P,'Fr')
    elif b=='CoatRight': w[k]=cloth(P,'Si')
    elif b=='Ribbon': w[k]=cloth(P,'Rib')
kb=[k for k in w if k.split('_')[0] in('Torso','Sash','Strap','Belt1','Belt2','Arm','Boot','Shoe','Sole','Pants')]
w['Belt3']=w['Belt1'][cKDTree(ms['Belt1']).query(ms['Belt3'])[1]]*0; P=ms['Belt3'].astype(float); a=ss((P[:,2]-Z(740))/(Z(640)-Z(740)))[:,None]; w['Belt3']=trunk(P)*a+leg(P)*(1-a)
PB=np.vstack([ms[k] for k in kb]); WB=np.vstack([w[k] for k in kb]); dB,iB=cKDTree(PB).query(ms['Gold'],k=4); q=np.exp(-dB/.006)+1e-9; q/=q.sum(1,keepdims=True); WG=(WB[iB]*q[...,None]).sum(1)
P=ms['Gold'].astype(float); E=ms['E_Gold']; nc_,lb=connected_components(coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),(len(P),len(P))),directed=False); dc=cKDTree(ms['CoatBack']).query(P)[0]; db=dB[:,0]; cape=np.zeros(len(P),bool)
for i in range(nc_):
    m=lb==i
    if np.median(dc[m])<np.median(db[m]) and np.median(P[m,1])>.05: cape|=m
wfr=cKDTree(ms['CoatFront']).query(P)[0]; fm=(wfr<db*.6)&(P[:,2]<Z(604))&(P[:,1]<0); print('gold islands',nc_,'on cape',cape.sum(),'on front panel',fm.sum()); WG[cape]=cloth(P[cape],'Cape')
for i in range(nc_):
    m=lb==i
    if fm[m].mean()>.5: WG[m]=cloth(P[m],'Fr')
# small gold pieces move as one rigid piece only when they sit on one bone; clean to 4 influences
for i in range(nc_):                      # two small plates inside the armpit belong to the chest: shared with the arm they were torn into long strips
    m=lb==i
    if m.sum()<200 and .12<P[m,0].mean()<.2 and 1.3<P[m,2].mean()<1.42: WG[m]=W(P[m],chest=1.)
w['Gold']=WG
for k in w:
    M=w[k]; o=np.argsort(-M,1)[:,4:]; np.put_along_axis(M,o,0,1); M/=M.sum(1,keepdims=True); w[k]=M
np.savez_compressed('anim/work/rig.npz',walk=WALK,rib_P=RP,rib_F=RF,col_P=ms['Collar'],col_F=cF,col_M=cM,grd_P=ms['NeckGuard'],grd_F=gF,grd_M=gM,scale=np.stack([SC.get(b,np.ones(n)) for b in BONES],1),rW=np.stack([r['WR'],r['WL']]),rF=np.stack([nz(r['FR']-r['ER']),nz(r['FL']-r['EL'])]),tail_keep=tk_,tail_P=tP_.astype(np.float32),bones=BONES,par=[PAR[b] or '' for b in BONES],heads=np.stack([JR[b] for b in BONES]),G=np.stack([G[b] for b in BONES],1).astype(np.float32),fr=fr,f=ft['f'],g=ft['g'],**{'W_'+k:v for k,v in w.items()})
if len(sys.argv)>1:
    ff=list(fr)
    for f in (78,110,151,171,192,208,219,227,231,264,320):
        i=ff.index(f); print(f,'low %.2f'%low[i],'lift %.2f'%lift[i],' fit z: '+' '.join(f'{a}{J(a)[i,2]:.2f}' for a in('AR','TR','AL','TL','P','N','H')),' FK ankle R %.2f L %.2f'%tuple((pts('foot'+s,r['A'+s],i))[2]-lift[i] for s in 'RL'),'N %.2f'%(pts('chest',r['N'],i)[2]-lift[i]))

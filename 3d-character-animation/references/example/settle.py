"""Calm body: what a viewer sees as shaking although every single frame fits the clip.
hips():  the turn of the hips while he stands, read from the belt buckle. Hip joints lie too close together in the picture: their marks gave swings of 80 deg to and fro, and both thighs shook with them.
trunk(): hips and chest on smooth paths.  legs(): knees on a smooth swing about the hip-ankle line, thigh rolled only with its own knee hinge; hips, ankles and feet stay.
head():  the head sits on a neck of fixed length whose foot is fixed to the chest. It turns as in the clip, but it can no longer slide about on the shoulders."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro
nz=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def glide(y,w,lam):
    n=len(y); D=np.diff(np.eye(n),2,axis=0); return np.linalg.solve(np.diag(w)+(D.T*lam[1:-1])@D+1e-9*np.eye(n),w[:,None]*y.reshape(n,-1)).reshape(y.shape)
def lam(fr,calm,punch,kick): return np.exp(np.interp(fr,[62,140,146,181,187,276,284,299,307,360],np.log([calm,calm,punch,punch,kick,kick,punch,punch,calm,calm])))
def smoothR(R,l): m=glide(R,np.ones(len(R)),l); U,_,V=np.linalg.svd(m); d=np.linalg.det(U@V); U[:,:,2]*=d[:,None]; return U@V
# frame: turn of the hips in deg, + = buckle towards image right
BUCKLE=np.array([(143,33),(146,36),(148,24),(150,9),(152,7),(154,13),(156,14),(158,4),(160,-8),(162,-10),(165,-4),(168,4),(170,16),(173,28),(177,31),(181,26),(282,-24),(284,-15),(286,-8),(288,-4),(290,-1),(292,6),(294,21),(296,31),(298,28),(300,16),(302,9),(305,6),(312,6),(320,8),(335,11),(360,11)],float)
def hips(fr,Rp):
    f=Rp@np.array([0,-1.,0]); y=np.degrees(np.unwrap(np.arctan2(f[:,0],-f[:,1]))); w=np.interp(fr,[138,144,179,185,279,284],[0,1,1,0,0,1]); t=np.interp(fr,BUCKLE[:,0],BUCKLE[:,1]); t=t+360*np.round((y-t)/360); y2=glide(y+w*(t-y),np.ones(len(y)),lam(fr,30,2.,.05)); d=np.radians(y2-y)
    print('HIPS turned back by at most %.0f deg, at %d'%(np.abs(y2-y)[62:].max(),62+np.abs(y2-y)[62:].argmax())); return Ro.from_rotvec(np.stack([0*d,0*d,d],1)).as_matrix()@Rp
def waist(fr,Rp,Rc,free=30.,more=14.):
    """chest against hips: past 30 deg it gets hard, 44 is the end"""
    yw=lambda R:np.degrees(np.unwrap(np.arctan2(R[:,0,1]*-1,R[:,1,1]))); t=(yw(Rc)-yw(Rp)+180)%360-180; t2=np.where(np.abs(t)>free,np.sign(t)*(free+more*np.tanh((np.abs(t)-free)/more)),t); d=np.radians(t2-t)*np.interp(fr,[181,187,276,284],[1,.5,.5,1]); print('WAIST turn taken back by at most %.0f deg'%np.degrees(np.abs(d)[62:].max())); return Ro.from_rotvec(np.stack([0*d,0*d,d],1)).as_matrix()@Rc
def trunk(X,NM,fr):
    l=lam(fr,40,1.5,.12); ix=[NM.index(j) for j in('P','N','QR','QL','SR','SL','H')]; o=X[:,ix].copy(); X[:,ix]=glide(o,np.ones(len(X)),l); d=np.linalg.norm(X[:,ix]-o,axis=-1)*100
    for s in 'RL':
        q=NM.index('Q'+s); iy=[NM.index(j+s) for j in 'KAT']; stand=np.interp(fr,[62,141,143,181,185,281,285,302,305],[.02,.02,.8,.8,.01,.01,.8,.8,.02]); X[:,iy]=glide(X[:,iy],np.where((fr<=142)|(fr>=306),40.,1.),stand)      # a foot that rests keeps its place: no rocking before a step
        if s=='L': air=np.interp(fr,[234,237,247,250,256,259,268,271],[.01,1.,1.,.01,.01,1.,1.,.01]); X[:,iy]=X[:,[q]]+glide(X[:,iy]-X[:,[q]],np.ones(len(X)),air)      # the leg that does not kick
    print('TRUNK smoothed, cm moved median %.1f max %.1f'%(np.median(d[62:]),d[62:].max()))
def legs(G,JR,fr,show=True):
    P=lambda b:np.einsum('fij,j->fi',G[b][:,:3,:3],np.array(JR[b],float))+G[b][:,:3,3]; n=len(fr); l=lam(fr,60,5,.15)
    for s in 'LR':
        t,k='thigh'+s,'shin'+s; Q,K,A=P(t),P(k),P('foot'+s); e=nz(A-Q); L=np.linalg.norm(A-Q,axis=1); a=((K-Q)*e).sum(1); d=K-Q-a[:,None]*e; h=np.linalg.norm(d,axis=1); d=d/np.maximum(h,1e-9)[:,None]
        d2=glide(d,np.clip(h/.12,.02,1),l); d2=nz(d2-(d2*e).sum(1,keepdims=True)*e); K2=Q+a[:,None]*e+h[:,None]*d2
        # roll of thigh and shin against the plane of the leg, smoothed: a thigh turns with its knee, not on its own
        def fm(x,y): z=nz(np.cross(x,y)); return np.stack([x,np.cross(z,x),z],-1)
        u1,v1,u2,v2=nz(K-Q),nz(A-K),nz(K2-Q),nz(A-K2); bend=np.linalg.norm(np.cross(u1,v1),axis=1); wt=np.clip((bend-.15)/.4,.01,1)
        for b,x1,x2,c in((t,u1,u2,Q),(k,v1,v2,K2)):
            F1=fm(u1,v1); F2=fm(u2,v2); q1=np.stack([x1,np.cross(F1[:,:,2],x1),F1[:,:,2]],-1); q2=np.stack([x2,np.cross(F2[:,:,2],x2),F2[:,:,2]],-1); loc=np.einsum('nji,njk->nik',q1,G[b][:,:3,:3])      # bone in the frame of the leg
            sw=np.cross(x1,x2); sn=np.linalg.norm(sw,axis=1); Rs=Ro.from_rotvec(sw/np.maximum(sn,1e-9)[:,None]*np.arctan2(sn,(x1*x2).sum(1))[:,None]).as_matrix()@G[b][:,:3,:3]
            al=np.unwrap(np.arctan2(loc[:,2,0],loc[:,1,0])); a2=glide(al,wt,l*.6); near=(np.interp(fr,[181,187,276,284],[1,0,0,1]))[:,None]
            Rn=np.einsum('nij,njk->nik',q2,np.einsum('nij,njk->nik',Ro.from_rotvec(np.stack([a2-al,0*al,0*al],1)).as_matrix(),loc)); dq=Ro.from_matrix(np.einsum('nij,nkj->nik',Rn,Rs)).as_rotvec(); G[b][:,:3,:3]=Ro.from_rotvec(dq*near).as_matrix()@Rs; G[b][:,:3,3]=c-np.einsum('nij,j->ni',G[b][:,:3,:3],np.array(JR[b],float))
        if show: print('LEGS',s,'knee moved cm: calm max %.1f punches max %.1f kicks max %.1f'%tuple(100*np.linalg.norm(K2-K,axis=1)[x:y].max() for x,y in((62,143),(143,184),(184,281))),'end max %.1f'%(100*np.linalg.norm(K2-K,axis=1)[281:].max()))
FOOT=np.array([0,.022,1.500])      # foot of the neck in the rest pose, between the collar bones and the spine
def head(G,JR,H0,fr,bend=14.):
    """FOOT -> top of the neck (joint 'head', base of the skull) has a fixed length; the head turns there. The lean of the neck is the one that brings the face closest to the clip, soft limit bend."""
    C=G['chest']; Rc=C[:,:3,:3]; T0=np.array(JR['head'],float); H0=np.array(H0,float); w=np.einsum('nij,j->ni',G['head'][:,:3,:3],H0)+G['head'][:,:3,3]; import gaze; Rh=smoothR(gaze.aim(fr,smoothR(G['head'][:,:3,:3],lam(fr,2,1.4,.45)),Rc),lam(fr,2,1.4,.25)); p=np.einsum('nij,j->ni',Rc,FOOT)+C[:,:3,3]
    v=np.einsum('nji,nj->ni',Rc,w-np.einsum('nij,j->ni',Rh,H0-T0)-p); c=(fr>=64)&(fr<=100); l0=T0-FOOT; L=np.linalg.norm(l0); r0=nz(nz(np.median(v[c],0))+nz(l0)); u=nz(v+r0*.04); ax=np.cross(np.broadcast_to(r0,u.shape),u); sn=np.linalg.norm(ax,axis=1); an=np.degrees(np.arctan2(sn,u@r0))
    rv=ax/np.maximum(sn,1e-9)[:,None]*(bend*np.tanh(an/bend/1.6))[:,None]; rv=glide(rv,np.ones(len(fr)),lam(fr,300,25,8)); t=p+np.einsum('nij,nj->ni',Rc,Ro.from_rotvec(np.radians(rv)).as_matrix()@r0*L)
    G['head'][:,:3,:3]=Rh; G['head'][:,:3,3]=t-np.einsum('nij,j->ni',Rh,T0); w2=np.einsum('nij,j->ni',Rh,H0)+G['head'][:,:3,3]
    Rn=smoothR(.5*Rc+.5*Rh,np.full(len(fr),.05)); x=np.einsum('nij,j->ni',Rn,nz(l0)); y=nz(t-p); ax=np.cross(x,y); sn=np.linalg.norm(ax,axis=1); R=Ro.from_rotvec(ax/np.maximum(sn,1e-9)[:,None]*np.arctan2(sn,(x*y).sum(1))[:,None]).as_matrix()@Rn; JR['neck']=FOOT.copy(); G['neck']=np.tile(np.eye(4),(len(fr),1,1)); G['neck'][:,:3,:3]=R; G['neck'][:,:3,3]=p-np.einsum('nij,j->ni',R,FOOT)
    m=np.linalg.norm(w2-w,axis=1)*100; print('HEAD on a neck of %.1f cm, skull centre %.1f cm above it; lean at most %.0f deg; head moved cm median %.1f 95%% %.1f max %.1f at %d'%(L*100,100*np.linalg.norm(H0-T0),np.linalg.norm(rv,axis=1)[62:].max(),np.median(m[62:]),np.percentile(m[62:],95),m[62:].max(),62+m[62:].argmax()),'calm place against rest cm',(100*(np.median(np.einsum('nji,nj->ni',Rc,t-p)[c],0)-l0)).round(1))
def clear(G,JR,fr,room=.004,most=.03,rounds=6):
    """Strong turns of the head can bring jaw or nape into the standing collar. The neck then leans away from it, smoothly over neighbouring frames; the collar never moves."""
    import collar as CO; P=CO.collar()[0].astype(float); V=np.load('anim/work/mesh.npz')['Head'].astype(float); o=V.mean(0); K=len(fr)
    def dirs(X): r=np.maximum(np.linalg.norm(X,axis=-1),1e-9); return ((np.arctan2(X[...,0],-X[...,1])+np.pi)/(2*np.pi)*48).astype(int)%48,((np.arccos(np.clip(X[...,2]/r,-1,1))/np.pi)*24).astype(int).clip(0,23)
    Rm=np.zeros((48,24)); a,b=dirs(V-o); np.maximum.at(Rm,(a,b),np.linalg.norm(V-o,axis=1)); Rm=np.where(Rm==0,np.median(Rm[Rm>0]),Rm); C=G['chest']; S=np.einsum('nij,vj->nvi',C[:,:3,:3],P)+C[:,None,:3,3]; sh=np.zeros((K,3)); F0=G['head'].copy(); first=None
    def depth(s):
        g=F0[:,:3,3]+np.einsum('nij,nj->ni',C[:,:3,:3],s); L=np.einsum('nji,nvj->nvi',F0[:,:3,:3],S-g[:,None])-o; a,b=dirs(L); d=Rm[a,b]-np.linalg.norm(L,axis=-1); d=np.where(L[...,2]<V[:,2].min()-o[2],-9,d); k=d.argmax(1); w=np.einsum('nij,nj->ni',F0[:,:3,:3],L[np.arange(K),k]); return d.max(1),np.einsum('nji,nj->ni',C[:,:3,:3],w)
    for _ in range(rounds):
        d,w=depth(sh); first=d if first is None else first; n=nz(w*[1,1,0]); sh=sh-n*np.maximum(d+room,0)[:,None]*.8*(d>-room)[:,None]; l=np.linalg.norm(sh,axis=1); sh*=np.minimum(1,most/np.maximum(l,1e-9))[:,None]
    x=sh.copy(); m=np.linalg.norm(sh,axis=1)>1e-4; q=np.array([.25,.6,.9,1,.9,.6,.25]); idx=np.nonzero(m)[0]; W=np.zeros(K); A=np.zeros((K,3))      # fade in and out over three frames
    for i in idx:
        for j in range(-3,4):
            if 0<=i+j<K: A[i+j]+=sh[i]*q[j+3]*np.linalg.norm(sh[i]); W[i+j]+=np.linalg.norm(sh[i]); 
    env=np.zeros(K)
    for i in idx:
        for j in range(-3,4):
            if 0<=i+j<K: env[i+j]=max(env[i+j],np.linalg.norm(sh[i])*q[j+3])
    s=nz(A)*env[:,None]; s=glide(s,np.ones(K),np.full(K,.3)); G['head'][:,:3,3]+=np.einsum('nij,nj->ni',C[:,:3,:3],s); d,_=depth(s)
    T0=np.array(JR['head'],float); t=np.einsum('nij,j->ni',G['head'][:,:3,:3],T0)+G['head'][:,:3,3]; p=np.einsum('nij,j->ni',G['neck'][:,:3,:3],FOOT)+G['neck'][:,:3,3]; x0=nz(np.einsum('nij,j->ni',G['neck'][:,:3,:3],T0-FOOT)); y=nz(t-p); ax=np.cross(x0,y); sn=np.linalg.norm(ax,axis=1); R=Ro.from_rotvec(ax/np.maximum(sn,1e-9)[:,None]*np.arctan2(sn,(x0*y).sum(1))[:,None]).as_matrix()@G['neck'][:,:3,:3]; G['neck'][:,:3,:3]=R; G['neck'][:,:3,3]=p-np.einsum('nij,j->ni',R,FOOT)
    print('CLEAR collar in the head, frames over 0.5 cm: %d > %d, deepest cm %.1f > %.1f, neck leant away by at most %.1f cm'%((first[62:]>.005).sum(),(d[62:]>.005).sum(),100*first[62:].max(),100*d[62:].max(),100*np.linalg.norm(s,axis=1).max()))
def elbows(G,JR,fr,most=141.):
    """An elbow cannot fold flat. A single frame beyond the limit is a reading error: the whole arm takes the middle between the frames around it, joint by joint."""
    n=len(fr); P=lambda b,p:np.einsum('nij,j->ni',G[b][:,:3,:3],np.array(JR[p],float))+G[b][:,:3,3]; done=[]
    for s in 'RL':
        U,F_,H=['uparm'+s,'forearm'+s,'hand'+s]; a,b,c=P(U,U),P(F_,F_),P(H,H); d=np.degrees(np.arccos(np.clip((nz(b-a)*nz(c-b)).sum(1),-1,1))); bad=np.nonzero(d>most)[0]
        for i in bad:
            j=i-1
            while j in bad: j-=1
            k=i+1
            while k in bad: k+=1
            if j<0 or k>=n: continue
            w=(i-j)/(k-j); sock=G['chest'][i,:3,:3].T@(a[i]-G['chest'][i,:3,3]); par='chest'; pos=a[i]
            for q in(U,F_,H):
                L=[G[par][x,:3,:3].T@G[q][x,:3,:3] for x in(j,k)]; r=Ro.from_matrix(L[0].T@L[1]).as_rotvec(); R=G[par][i,:3,:3]@L[0]@Ro.from_rotvec(r*w).as_matrix()
                if q!=U: pos=G[par][i,:3,:3]@np.array(JR[q],float)+G[par][i,:3,3]
                G[q][i,:3,:3]=R; G[q][i,:3,3]=pos-R@np.array(JR[q],float); par=q
            done.append((int(fr[i]),s,int(d[i])))
    print('ELBOW folded too far, taken from the frames around it:',done)

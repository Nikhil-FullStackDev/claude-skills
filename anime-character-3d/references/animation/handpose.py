"""One hand with real finger joints: sizes, joint places, poses and the timeline. Local frame, metres: X from the wrist to the fingertips, Y towards the thumb, Z out of the palm.
A pose = 4 fingers x (knuckle, spread, middle joint, end joint) + thumb (in towards the index, over the palm, roll, knuckle, end joint), all in deg; + = the way a hand closes."""
import os,numpy as np
SIZE=.203; HEM=.74; HEMT=.30; F='IMRP'      # wrist to fingertip; where the glove ends on fingers and thumb (share of the first bone); index, middle, ring, little finger
u=lambda v:np.asarray(v,float)/np.linalg.norm(v)
BN=[f+k for f in F for k in('1a','1','2a','2','3')]+['T1','T2','T3']                 # 1a, 2a: half way at knuckle and middle joint, so a bent finger keeps its thickness
PAR={**{f+'1a':None for f in F},**{f+'1':None for f in F},**{f+'2a':f+'1' for f in F},**{f+'2':f+'1' for f in F},**{f+'3':f+'2' for f in F},'T1':None,'T2':'T1','T3':'T2'}
POSE=dict(
 fist =((99,0,103,52),(93,10,105,55),(90,5,104,55),(88,10,101,52),(11,23,57,63,45)),
 loose=((89,1,88,44),(87,8,90,46),(84,5,90,46),(82,9,86,44),(8,27,57,53,46)),
 relax=((22,1,34,18),(28,0,38,20),(33,-1,42,22),(38,-3,44,22),(4,10,6,14,16)),
 open =((2,3,7,4),(0,0,6,3),(3,-3,8,4),(7,-8,10,6),(-2,2,0,4,4)),
 push =((2,-3,3,2),(0,-1,3,2),(2,1,4,2),(5,2,7,4),(-31,-12,0,0,2)),
 blade=((5,-3,9,5),(3,0,8,4),(5,2,9,5),(8,3,12,6),(16,6,10,14,14)),
 floor=((-22,9,20,-4),(-24,1,22,-4),(-22,-7,22,-4),(-16,-17,22,-4),(-10,8,0,4,-6)))
P_=lambda q:np.array([*np.ravel(POSE[q][:4]),*POSE[q][4]],float)
def R_(ax,d):
    d=np.radians(np.atleast_1d(np.asarray(d,float))); x,y,z=ax=u(ax); K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return np.eye(3)+np.sin(d)[:,None,None]*K+(1-np.cos(d))[:,None,None]*(K@K)
_g={}
def geo():
    if not _g: z=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'hands.npz')); _g.update({k:z[k] for k in z.files})
    return _g
def cuff(V,s):
    """the end of the glove tapers and follows the middle of the gold cuff, so it does not stick out beside it (V in the hand's local frame)"""
    V=np.array(V,float); x=V[:,0]; k=np.clip((.012-x)/.03,0,1)[:,None]*.3; c=np.array([.002,0.]); V[:,1:]=c+(V[:,1:]-c)*(1-k); w=np.clip((.045-x)/.05,0,1); w=w*w*(3-2*w); V[:,1:]+=w[:,None]*np.array({'R':[-.002,-.002],'L':[-.0085,-.002]}[s]); return V
def fk(p):
    """p (n,21) deg -> dict bone -> (n,4,4) in the hand's local frame (rest = hand as modelled)"""
    p=np.atleast_2d(np.asarray(p,float)); n=len(p); g=geo(); J={b:g['J'][i].astype(float) for i,b in enumerate(BN)}; M={}
    def tr(R,c): T=np.tile(np.eye(4),(n,1,1)); T[:,:3,:3]=R; T[:,:3,3]=c-np.einsum('nij,j->ni',T[:,:3,:3],c); return T
    for i,f in enumerate(F):
        a,s,b,c=(p[:,4*i:4*i+4]-g['A0'][i]).T; x=g['AX'][i]; k=np.clip((60-p[:,4*i])/60,0,1); lean=R_((-1,0,0),p[:,4*i+1]*(1-k))      # a bent knuckle does not spread, it leans towards its neighbour
        M[f+'1']=tr(lean@R_((0,0,1),p[:,4*i+1]*k+g['A0'][i][1]*-1)@R_(x,a),J[f+'1']); M[f+'1a']=tr(R_((0,0,1),(p[:,4*i+1]*k-g['A0'][i][1])/2)@R_(x,a/2),J[f+'1']); M[f+'2a']=M[f+'1']@tr(R_(x,b/2),J[f+'2']); M[f+'2']=M[f+'1']@tr(R_(x,b),J[f+'2']); M[f+'3']=M[f+'2']@tr(R_(x,c),J[f+'3'])
    a,b,r,c,d=p[:,16:21].T; M['T1']=tr(R_((0,0,-1),a)@R_((0,-1,0),b)@R_(g['TT'],r),J['T1']); M['T2']=M['T1']@tr(R_(g['TX'],c),J['T2']); M['T3']=M['T2']@tr(R_(g['TX'],d),J['T3']); return M
# when each hand opens and closes (frame, pose), read from the enlarged clip (cliphand.py); between two different poses the fingers travel, the little finger first
TIME=dict(
 R=[(0,'fist'),(166,'fist'),(171,'push'),(180,'push'),(184,'relax'),(186,'blade'),(188,'open'),(192,'fist'),(263,'fist'),(268,'relax'),(270,'open'),(274,'relax'),(279,'fist'),(360,'fist')],
 L=[(0,'fist'),(181,'fist'),(185,'blade'),(187,'blade'),(190,'relax'),(193,'relax'),(196,'open'),(198,'relax'),(202,'fist'),(213,'fist'),(218,'open'),(220,'floor'),(229,'floor'),(231,'relax'),(234,'fist'),(261,'fist'),(264,'blade'),(267,'blade'),(271,'fist'),(298,'fist'),(302,'push'),(309,'push'),(312,'loose'),(314,'loose'),(317,'fist'),(360,'fist')])
LAG=np.array([.9]*4+[.6]*4+[.3]*4+[0.]*4+[.7]*5)
def track(s,fr):
    from scipy.interpolate import PchipInterpolator
    k=TIME[s]; x=np.array([q[0] for q in k],float); y=np.stack([P_(q[1]) for q in k]); f=PchipInterpolator(x,y,axis=0); fr=np.asarray(fr,float); o=np.stack([f(np.clip(fr-LAG[c],0,x[-1]))[:,c] for c in range(21)],1)
    # the thumb lies over the fingers: it closes last and opens first, or it would pass through them
    w=fr.copy()
    for (a,p),(b,q) in zip(k,k[1:]):
        if p==q or not {p,q}&{'fist','loose'}: continue
        if q in('fist','loose'): m=(fr>a)&(fr<b+1); w[m]=a+(b-a)*np.clip((fr[m]-a-.55*(b-a))/(.45*(b-a)+1),0,1)
        else: m=(fr>a)&(fr<b); w[m]=a+(b-a)*np.clip((fr[m]-a)/(b-a)/.5,0,1)
    o[:,16:]=f(np.clip(w,0,x[-1]))[:,16:]; return o
def frame(s,w,e):
    """3x3 (columns X,Y,Z of the hand in the resting model) for side s, w wrist, e direction of the forearm"""
    a=u(e); l=np.array([1.,0,0]); l=u(l-(l@a)*a); th=1 if s=='R' else -1; return np.stack([a,l*th,-np.cross(a,l)],1)

"""Leg paths in the fast parts, solved over time instead of frame by frame.
Per run and leg: hip fixed; knee and ankle free. Terms: bone lengths, ankle and knee on their view lines (a few cm of play), knee bend as the clip shows it (B), depth of the ankle against the hip on ONE side
through the whole swing (DY, m, + = away from the camera), knee bends its natural way, small changes of speed. Frames without a table entry stay near where they were."""
import numpy as np
from scipy.optimize import least_squares
RUNS=[
 # spinning kick: back to the camera at 203, so the leg rises on the far side, passes over and comes down on his right
 ('R',201,213,{202:75,203:62,204:35,205:12,206:10,207:8,208:10,209:12,210:28,211:42,212:46},{202:.05,203:.28,204:.36,205:.20,206:-.66,207:-.70,208:-.28,209:-.10,210:-.02,211:.06,212:.14}),
 ('L',200,208,{202:42,203:36,204:32,205:28,206:18,207:14},{202:-.05,203:.02,204:.10,205:.17,206:.22}),
 # first kick: standing leg and the raised left leg
 ('R',186,192,{188:36,189:33,190:30,191:26},{}),
 ('L',185,196,{186:105,187:115,188:118,189:112,191:15,192:8,193:10,194:16},{186:.10,187:.0,188:-.18}),
 # sweep: leg shoots out to the side, comes round in front, ends behind him
 ('R',220,224,{221:114,222:80,223:14},{221:.06,222:.08,223:.12}),
 ('R',230,237,{},{231:.56,232:.46,233:.27,234:.16,235:.15,236:.05}),('L',231,236,{},{}),
 # first jump kick: leg goes back (237-238), heel folds to the seat (240), knee leads towards the camera (241), shin whips out last (242-243)
 ('R',236,250,{238:66,239:98,240:120,241:105,242:16,243:8,244:8,245:22,246:38,247:50},{237:.22,238:.26,239:.10,240:-.10,241:-.24,242:-.62,243:-.52,244:-.40,245:-.40,246:-.38,247:-.30,248:-.22}),
 ('L',248,251,{249:40},{}),
 # second jump kick, tucked leg: foot behind him while he faces us, under him when he has turned round
 ('L',255,274,{256:60,257:62,258:75,259:72,260:50,267:122,268:104,269:92,270:64,271:50},{257:-.02,258:-.05,259:-.10,260:.05,261:.05,262:.15,263:.25,264:.27,265:.24,266:.12,267:-.02,268:-.16,269:-.12,270:-.08,271:-.04,272:-.05,273:-.12}),
 # second jump kick: up in front of him from his right to his left
 ('R',255,273,{257:18,258:22,259:28,260:82,261:100,262:58,263:22,264:8,265:8,266:18,267:64,268:93,269:92,270:54,271:42},{258:.08,259:.12,260:.0,261:-.08,262:-.42,263:-.74,264:-.70,265:-.48,266:-.40,267:-.30,268:.08,269:.10,270:.06,271:.06,272:.05}),
]
# knee depth against the hip to start from, where the thigh would otherwise be read as pointing behind him (m, - = towards the camera)
KD={('L',186):-.16,('L',187):-.27}
PX=[240,241,245,248,261,262,267,269]; PY=[0,.85,.8,0,0,.8,.75,0]
cam=np.array([0,-3.5,.55]); u_=lambda v:v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9); up=np.array([0,0,1.])
def swing(a,b): v=np.cross(a,b); w=1+a@b; K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K/max(w,.02)
TOE={'R':[],'L':[]}
EX={'R':[221,222,233,234,235,236,258,259,260,261,262,263,267,268,269,270],'L':[232,233,234,235,256,257,258,259,260,269,270]}      # frames aimed straight at the joints marked on the clip, not at the first fit
# knee hidden by the cloak in the clip: it leads the turn of the body (thigh direction, m)
HID={('L',233):(-.12,-.28,-.27),('L',234):(-.05,-.30,-.28)}
# standing in guard: knee turned round the hip-ankle line towards the camera, over the toes (deg), joints hip and ankle stay
OVER={'L':([102,110,134,142,147,308,316,360],[0,36,36,24,0,0,24,24])}
def over(X,NM):
    from scipy.spatial.transform import Rotation as Ro
    for s,(x,y) in OVER.items():
        q,k,a=[NM.index(j+s) for j in 'QKA']
        for f in range(len(X)):
            w=np.radians(np.interp(f,x,y,0,y[-1]))
            if w>0: e=u_(X[f,a]-X[f,q]); h=X[f,k]-X[f,q]; c=[Ro.from_rotvec(e*w*j).apply(h) for j in(-1,1)]; X[f,k]=X[f,q]+min(c,key=lambda v:v[1])
def aim(X,NM,fo,g):
    over(X,NM)
    for j,q in dict(KL=(350,168),AL=(360,228)).items():      # 189, blurred in the clip: knee up at the chest, foot still tucked, before the shin snaps out at 191
        i=NM.index(j); f=189; d=3.5+.5*(X[188,i,1]+X[190,i,1]); hz=g[f]-fo[f]*.55/3.5; X[f,i]=[(q[0]-384)*d/fo[f],d-3.5,.55-(q[1]-hz)*d/fo[f]]
    from marks import load,J; M=load()
    for s,Fs in EX.items():
        for f in sorted(set(Fs)|set(TOE[s])):
            for j in ('KAT' if f in Fs else 'T'):
                q=M[f]['p'][J.index(j+s)] if f in M else [np.nan]
                if np.isnan(q).any() or (j=='K' and (s,f) in HID): continue
                i=NM.index(j+s); d=3.5+X[f,i,1]; hz=g[f]-fo[f]*.55/3.5; X[f,i]=[(q[0]-384)*d/fo[f],X[f,i,1],.55-(q[1]-hz)*d/fo[f]]
    for (s,f),d in HID.items(): X[f,NM.index('K'+s)]=X[f,NM.index('Q'+s)]+np.array(d)
# chamber of the first jump kick: one blurred frame. The knee leads up towards the camera and opens on the way (240: 121, 241: about 57, 242: 27 deg); shin half way between its two neighbours.
# (a heel folded back beside the hip here read as a broken leg: folded sideways for one frame.) thigh, shin, foot direction (x right, y away, z up)
FOLD={('R',241):((.46,-.87,.12),(-.25,-.80,-.50),(-.05,-.86,-.50))}
def apply(X,NM,show=True):
    LT={s:np.median(np.linalg.norm(X[:,NM.index('T'+s)]-X[:,NM.index('A'+s)],axis=1)) for s in 'RL'}
    for s,a,b,B,DY in RUNS:
        q,k,c,t=[NM.index(n+s) for n in 'QKAT']; F=np.arange(a,b+1); n=len(F); Q,K0,A0,T0=[X[F,i].copy() for i in(q,k,c,t)]; l1=np.median(np.linalg.norm(X[:,k]-X[:,q],axis=1)); l2=np.median(np.linalg.norm(X[:,c]-X[:,k],axis=1)); L=l1+l2
        lat=X[F,NM.index('QL')]-X[F,NM.index('QR')]; lat[:,2]=0; fw=np.cross(u_(lat),up); dk,da=u_(K0-cam),u_(A0-cam); free=np.array([f in B or f in DY for f in F]); free|=np.array([f in EX[s] for f in F]); free[0]=free[-1]=False; ex=np.array([f in EX[s] for f in F]); sp=np.array([s=='R' and 203<=f<=211 for f in F])      # spinning kick: the leg really is that fast
        ch=np.array([np.sqrt(l1*l1+l2*l2+2*l1*l2*np.cos(np.radians(B[f]))) if f in B else 0 for f in F]); hb=ch>0; hd=np.array([f in DY for f in F]); dy=np.array([DY.get(f,0) for f in F]); off=lambda P,d:(P-cam)-((P-cam)*d).sum(-1,keepdims=True)*d
        x0=np.stack([K0,A0],1)
        for i in np.where(hd)[0]:
            y=Q[i,1]+dy[i]; A=cam+(A0[i]-cam)*(3.5+y)/(3.5+A0[i,1]); m=(Q[i]+A)/2; x0[i,1]=A; x0[i,0]=m+fw[i]*.05+(cam+(K0[i]-cam)*(3.5+m[1])/(3.5+K0[i,1])-m)*.5
        for i,f in enumerate(F):
            if (s,f) in KD: y=Q[i,1]+KD[s,f]; K0[i]=x0[i,0]=cam+(K0[i]-cam)*(3.5+y)/(3.5+K0[i,1])
        P0,P1=[np.stack([X[g,k]-X[g,q],X[g,c]-X[g,q]]) for g in(max(a-1,0),min(b+1,len(X)-1))]
        def res(v):
            x=v.reshape(n,2,3); K,A=x[:,0],x[:,1]; r=[(np.linalg.norm(K-Q,axis=1)-l1)/.002,(np.linalg.norm(A-K,axis=1)-l2)/.002]
            r+=[(off(A,da)/np.where(ex,.012,np.where(free,.028,.02))[:,None]).ravel(),(off(K,dk)/np.where(ex,.018,np.where(free,.05,.03))[:,None]).ravel()]
            r+=[((np.linalg.norm(A-Q,axis=1)-ch)/.012)[hb],((A[:,1]-Q[:,1]-dy)/np.where(ex,.05,np.where(sp,.07,.09)))[hd],((x-np.stack([K0,A0],1))[~free]/.012).ravel(),((x-np.stack([K0,A0],1))[free&~hd]/.25).ravel()]
            d=np.concatenate([P0[None],np.stack([K-Q,A-Q],1),P1[None]]); r.append((np.diff(d,n=2,axis=0)/np.where(ex|sp,.45,.16)[:,None,None]).ravel())
            e=u_(A-Q); m=[]                                       # knee cap side
            for i in range(n): ant=swing(-up,e[i])@fw[i]; h=K[i]-Q[i]; h=h-(h@e[i])*e[i]; m.append(max(.35*np.linalg.norm(h)-h@ant,0)/.03)
            r.append(np.array(m)*free); return np.concatenate(r)
        o=least_squares(res,x0.ravel(),max_nfev=200); x=o.x.reshape(n,2,3)
        for i,f in enumerate(F):
            K,A=x[i]; K=Q[i]+u_(K-Q[i])*l1; A=K+u_(A-K)*l2; l3=LT[s]; X[f,k],X[f,c]=K,A; T=A+u_(T0[i]-A0[i])*l3
            if hd[i] and s=='R' and 204<=f<=211:        # leg changed side: boot side-on, toes on their own view line
                dt=u_(T0[i]-cam); p=A-cam; g=p@dt; h=l3*l3-(p@p-g*g); T=min((cam+dt*(g+j*np.sqrt(max(h,0))) for j in(-1,1)),key=lambda P:abs(P[1]-A[1])); T=A+u_(T-A)*l3
            w=np.interp(f,PX,PY) if s=='R' else 0            # jump kicks: toes stretched along the leg, so the sole does not face the camera
            if w>0: T=A+u_(u_(A-K)*w+u_(T-A)*(1-w))*l3
            if s=='R' and f in TOE['R'] and np.isfinite(T0[i]).all():      # boot: toes on their marked view line, the solution nearer to the leg's own side
                dt=u_(T0[i]-cam); p=A-cam; g=p@dt; h=l3*l3-(p@p-g*g); T=min((cam+dt*(g+j*np.sqrt(max(h,0))) for j in(-1,1)),key=lambda P:np.linalg.norm(P-T)); T=A+u_(T-A)*l3
            X[f,t]=T
            if (s,f) in FOLD: K=Q[i]+u_(np.array(FOLD[s,f][0]))*l1; A=K+u_(np.array(FOLD[s,f][1]))*l2; X[f,k],X[f,c],X[f,t]=K,A,A+u_(np.array(FOLD[s,f][2]))*l3
            if show and free[i]: print('LEG',s,f,'bend %d depth %+.2f'%(np.degrees(np.arccos(np.clip(u_(K-Q[i])@u_(A-K),-1,1))),A[1]-Q[i,1]),'off the clip cm: ankle %.1f knee %.1f'%(100*np.linalg.norm(off(A[None],da[i:i+1])),100*np.linalg.norm(off(K[None],dk[i:i+1]))))

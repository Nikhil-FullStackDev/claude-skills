"""Boots in the air, set by the SOLE, not by the line ankle -> toe marks (that line slopes about 24 deg down inside the boot, so a boot aimed by it sits too flat).
KEY[side][frame]=((heel -> toe along the sole),(direction the sole faces)), x right, y away from the camera, z up, read from the enlarged clip (clipfoot.py; compare with footview.py).
The ankle then gives only what a human ankle gives: down 62, up 25 (38 under body weight), tilt 32, turn 30 deg; more turn than that comes from the whole leg (legroll.py)."""
import numpy as np
from scipy.spatial.transform import Rotation as Ro
u=lambda v:np.asarray(v,float)/max(np.linalg.norm(v),1e-9)
TR=dict(R=u((-.223,-.975,0)),L=u((.232,-.973,0)))       # heel -> toe of the boots at rest
KEY=dict(
 R={202:(-18,3,21),203:(-17,14,20),204:(-18,26,19),205:(-20,35,20),206:(-19,52,16),207:(-15,41,12),208:(-24,30,27),209:(-26,25,30),210:(-22,24,26),211:(-15,26,19),212:(-7,29,10),213:(1,31,2),      # spinning hook kick: the heel leads, the toes trail (footfit.py: turn, point, tilt of the ankle)
    220:((-.75,-.15,-.62),(.6,.1,-.75)),221:((-.45,-.3,-.8),(.6,.4,-.6)),222:((-.75,-.2,-.5),(-.3,.5,-.8)),223:((-.84,-.3,-.38),(-.4,.5,-.75)),224:((-.72,-.55,-.35),(-.45,.15,-.85)),
    225:((-.6,-.7,-.05),(-.1,-.55,-.8)),226:((.85,-.45,-.12),(-.1,-.7,-.7)),227:((.95,-.1,-.1),(-.1,-.7,-.7)),228:((.9,.15,-.3),(-.2,-.4,-.9)),
    232:((-.7,.2,-.4),(.2,.1,-.95)),233:((-.95,-.12,-.03),(0,0,-1)),234:((-.95,-.28,0),(0,0,-1)),235:((-.95,-.32,0),(0,0,-1)),236:((-.8,-.5,-.12),(.1,.05,-1)),237:((-.55,-.35,-.6),(.6,.1,-.7)),238:((-.41,-.2,-.88),(.75,.4,-.5)),239:((-.62,-.05,-.75),(.6,.45,-.65)),240:((-.45,.15,-.87),(.4,.85,-.1)),241:50,
    242:((.55,.3,.75),(.55,-.55,-.4)),243:((.84,.2,.5),(.2,-.8,-.5)),244:((.85,.2,.46),(.25,-.65,-.7)),245:((.96,.1,.18),(0,-.8,-.55)),246:((.9,-.1,-.36),(-.3,-.45,-.85)),247:((.83,-.1,-.55),(-.45,-.4,-.8)),248:((.8,-.1,-.6),(-.5,-.3,-.8)),249:((.85,.05,-.42),(-.4,-.1,-.85)),
    257:((.62,-.05,-.75),(-.55,.1,-.8)),258:((-.3,-.1,-.9),(.85,.3,-.35)),259:((-.2,0,-.97),(.95,.15,-.25)),260:((-.4,-.1,-.9),(.8,.35,-.4)),261:(-29,5,30),262:(-28,16,30),263:(-2,35,22),264:(13,49,14),265:(22,48,6),266:(28,49,-3),267:(28,50,-9),268:((.35,.7,-.55),(0,-.6,-.8)),269:((-.05,.6,-.78),(0,-.75,-.6)),270:((-.75,.4,-.42),(-.3,-.35,-.9))},
 L={221:((.93,-.3,-.12),(-.15,-.1,-1)),222:((.95,-.25,-.15),(-.2,-.1,-1)),223:((.92,-.25,-.28),(-.3,-.1,-.95)),224:((.88,-.2,-.42),(-.42,-.1,-.9)),225:((.85,-.1,-.5),(-.5,-.15,-.85)),226:((.8,.1,-.58),(-.55,-.35,-.75)),227:((.72,.2,-.65),(-.6,-.45,-.65)),228:((.3,.5,-.78),(-.2,-.75,-.6)),
    229:((-.1,.55,-.8),(.2,-.75,-.6)),230:((-.42,.4,-.78),(.65,-.4,-.6)),231:((-.6,.2,-.73),(.72,-.25,-.65)),232:((-.5,-.1,-.75),(.7,-.3,-.6)),233:((-.3,-.7,-.45),(.3,-.35,-.85)),
    238:((-.05,-.2,-.97),(-.2,.95,-.2)),239:((.1,-.1,-.98),(-.8,.55,-.1)),240:((-.12,.1,-.99),(-.9,.4,.1)),241:((-.3,0,-.95),(-.94,.1,.3)),242:((-.3,0,-.95),(-.95,-.1,.28)),243:((-.42,0,-.9),(-.9,-.1,.4)),244:((-.55,0,-.82),(-.82,-.1,.55)),245:((-.4,0,-.9),(-.9,-.15,.4)),
    246:((-.25,.1,-.96),(-.65,-.75,.1)),247:((.08,.1,-1),(-.2,-.95,-.1)),248:((.28,.2,-.93),(-.2,-.9,-.25)),249:((.1,.45,-.88),(0,-.85,-.45)),
    257:((-.25,.1,-.95),(.8,-.45,-.3)),258:((-.45,-.1,-.85),(.8,.2,-.5)),259:((-.68,-.1,-.7),(.68,.15,-.7)),260:40,261:((-.15,0,-.98),(-.5,.85,0)),262:((-.03,0,-1),(-.95,.25,0)),263:((-.25,.05,-.96),(-.95,-.1,.25)),264:((-.2,.05,-.97),(-.96,-.1,.2)),
    265:((.1,.1,-.99),(-.97,-.2,-.1)),266:((.3,.1,-.95),(-.6,-.78,-.1)),267:((.23,.1,-.97),(-.25,-.96,-.1)),268:((.35,.1,-.93),(-.2,-.95,-.15)),269:((.2,.25,-.94),(0,-.95,-.25)),270:((-.05,.3,-.95),(.35,-.85,-.35)),271:((-.52,-.1,-.8),(.8,0,-.55)),272:((-.82,-.2,-.42),(.42,0,-.9))})
def frame(t,n): t=u(t); n=np.asarray(n,float); n=u(n-(n@t)*t); return np.stack([t,n,np.cross(t,n)],1)
def target(s,f,Rk=None):
    """a single number instead of two directions: hidden or blurred in the clip, foot simply pointed that many deg"""
    if np.isscalar(KEY[s][f]): return Rk@join(s,0,KEY[s][f],0)
    if np.isscalar(KEY[s][f][0]): return Rk@join(s,*KEY[s][f])      # three ankle angles
    t,n=KEY[s][f]; return frame(t,n)@frame(TR[s],(0,0,-1.)).T
soft=lambda a,lo,hi:np.where(a>hi-8,hi-8+8*np.tanh((a-hi+8)/8),np.where(a<lo+8,lo+8+8*np.tanh((a-lo-8)/8),a))
def split(s,rel):
    """turn about the shin (+ = toes outwards), then point (+ = toes down) and tilt, deg"""
    q=Ro.from_matrix(rel).as_quat(); tw=2*np.arctan2(q[2],q[3]); tw=(tw+np.pi)%(2*np.pi)-np.pi; sw=(Ro.from_matrix(rel)*Ro.from_rotvec([0,0,-tw])).as_rotvec(); t=TR[s]; lat=np.cross(t,[0,0,-1.]); return np.degrees(tw)*(1 if s=='L' else -1),np.degrees(sw@lat),np.degrees(sw@t)
def join(s,tw,fl,ti): t=TR[s]; lat=np.cross(t,[0,0,-1.]); return (Ro.from_rotvec(np.radians(fl)*lat+np.radians(ti)*t)*Ro.from_rotvec([0,0,np.radians(tw)*(1 if s=='L' else -1)])).as_matrix()
LIM=((-30,30),(-38,68),(-32,32))      # up to 38 only under body weight in the deep squat
def human(s,Rk,R): a=split(s,Rk.T@R); b=[float(soft(x,*l)) for x,l in zip(a,LIM)]; return Rk@join(s,*b),a,b
def final(G,JR,fr,show=True):
    for s in 'RL':
        b='foot'+s; o=[]
        for i,f in enumerate(fr):
            if f not in KEY[s]: continue
            Rk=G['shin'+s][i,:3,:3]; a=G['shin'+s][i,:3,:3]@JR[b]+G['shin'+s][i,:3,3]; T=target(s,f,Rk); R,x,y=human(s,Rk,T); G[b][i,:3,:3]=R; G[b][i,:3,3]=a-R@JR[b]; o.append((int(f),round(np.degrees(Ro.from_matrix(R.T@T).magnitude())),*[round(v) for v in y]))
        if show: print('BOOT',s,'frame, deg off the reading, turn, point, tilt:',o)
def loop(fr,s,Rk,rv):
    """inside the solver: relative turn of the keyed frames, so the ankle height is solved for the true boot"""
    rv=rv.copy()
    for i,f in enumerate(fr):
        if f in KEY[s]: rv[i]=Ro.from_matrix(Rk[i].T@human(s,Rk[i],target(s,f,Rk[i]))[0]).as_rotvec()
    return rv

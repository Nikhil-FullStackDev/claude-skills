"""Draw a clean vector anime face, one PNG per expression, from a few measurements in sheet pixels.
python paint_face.py face.json OUTDIR   ->  neutral, angry, focused, surprised, smirk, calm
face.json: {"window":[x0,y0,x1,y1], "cx":190, "skin":"#..","shade":"#..","ink":"#..","lip":"#..","iris":"#..","brow":"#..",
 "eye":{"dx":13,"row":105,"w":15,"h":9,"tilt":1.0}, "brow_row":96,"brow_w":17,"brow_thick":2.2,"brow_tilt":3,
 "nose_row":124,"mouth_row":134,"mouth_w":12, "blush":"#.." (optional), "expressions":[...] (optional; also knows "sad"), "lash":1.3}
window must be the same as face.window in character.json. tilt > 0 = outer corner higher; brow_tilt > 0 = angry (inner end lower)."""
import sys,json,os,numpy as np
from PIL import Image,ImageDraw
F=json.load(open(sys.argv[1])); O=sys.argv[2]; os.makedirs(O,exist_ok=True); x0,y0,x1,y1=F['window']; K=min(24,max(6,1500//(x1-x0))); SS=2; Q=K*SS
def crom(P,n=16,closed=False):
    P=np.array(P,float); E=np.vstack([P[-1:],P,P[:2]]) if closed else np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); o=[]
    for i in range(len(E)-3):
        a,b,c,d=E[i:i+4]
        for f in np.linspace(0,1,n,endpoint=False): o.append(.5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-a-3*c+d)*f**3))
    return np.array(o if closed else o+[P[-1]])
class Pen:
    def __init__(s): s.im=Image.new('RGB',((x1-x0)*Q,(y1-y0)*Q),F['skin'])
    def px(s,P): return [((x-x0)*Q,(y-y0)*Q) for x,y in P]
    def poly(s,P,c,curve=True,clip=None):
        m=Image.new('L',s.im.size,0); ImageDraw.Draw(m).polygon(s.px(crom(P,closed=True) if curve else P),fill=255)
        if clip is not None: m=Image.fromarray(np.minimum(np.asarray(m),clip))
        s.im.paste(Image.new('RGB',s.im.size,c),mask=m); return np.asarray(m)
    def line(s,P,w,c):
        P=crom(P); w=np.interp(np.linspace(0,1,len(P)),np.linspace(0,1,len(w)),w)*Q/2; d=ImageDraw.Draw(s.im); q=s.px(P)
        for i in range(len(q)-1):
            for t in np.linspace(0,1,8): x=q[i][0]*(1-t)+q[i+1][0]*t; y=q[i][1]*(1-t)+q[i+1][1]*t; r=w[i]*(1-t)+w[i+1]*t; d.ellipse([x-r,y-r,x+r,y+r],fill=c)
    def disc(s,c,rx,ry,col,clip=None): t=np.linspace(0,2*np.pi,72)[:-1]; return s.poly(np.stack([c[0]+rx*np.cos(t),c[1]+ry*np.sin(t)],1),col,False,clip)
hexc=lambda h:np.array([int(h[i:i+2],16) for i in(1,3,5)],float); mixc=lambda a,b,t:'#%02x%02x%02x'%tuple(int(v) for v in hexc(a)*(1-t)+hexc(b)*t)
def draw(ex):
    p=Pen(); e=F['eye']; cx=F['cx']; ink=F['ink']; lash=F.get('lash',1.3); open_={'surprised':1.3,'calm':0,'focused':.8,'angry':.9,'smirk':.88,'sad':.72}.get(ex,1)
    bt=F.get('brow_tilt',0)+{'angry':3.2,'focused':2,'surprised':-1.5,'smirk':.8,'sad':-1.6}.get(ex,0); bd={'surprised':-3.4,'angry':1.2,'focused':1,'calm':1.2}.get(ex,0)
    for s in(-1,1):
        X=lambda t:cx+s*(e['dx']+t*e['w']/2); R=lambda t,v:e['row']-e.get('tilt',0)*t-v*e['h']/2          # t: -1 inner .. 1 outer
        if ex=='calm': p.line([(X(-1),R(-1,-.1)),(X(-.3),R(-.3,-.62)),(X(.4),R(.4,-.6)),(X(1.08),R(1,.1))],[.4*lash,lash,lash,.5*lash],ink)
        else:
            h=open_; W=[(X(-1),R(-1,-.1*h)),(X(-.62),R(-.6,.72*h)),(X(0),R(0,1.0*h)),(X(.65),R(.6,.78*h)),(X(1),R(1,.15*h)),(X(.72),R(.7,-.72*h)),(X(0),R(0,-1.0*h)),(X(-.65),R(-.6,-.75*h))]
            c=p.poly(W,'#f6f5f6'); p.line([(X(-.9),R(-.9,.5*h)),(X(0),R(0,.92*h)),(X(.9),R(.9,.5*h))],[e['h']*.16]*2,'#c3c4d2')
            r=e['h']*.56*(.82 if ex=='surprised' else 1); C=(X(-.03),R(0,.02)); p.disc(C,r*.92,r,mixc(F['iris'],ink,.72),c); p.disc((C[0],C[1]+r*.1),r*.76,r*.84,F['iris'],c); p.disc((C[0],C[1]+r*.42),r*.5,r*.42,mixc(F['iris'],'#ffffff',.35),c); p.disc(C,r*.4,r*.46,mixc(ink,'#000000',.3),c)
            p.poly([(C[0]-r,C[1]-r*1.1),(C[0]+r,C[1]-r*1.1),(C[0]+r,C[1]-r*.5),(C[0],C[1]-r*.34),(C[0]-r,C[1]-r*.5)],mixc(F['iris'],ink,.8),False,c)
            p.disc((C[0]-r*.32,C[1]-r*.34),r*.26,r*.3,'#ffffff',c); p.disc((C[0]+r*.36,C[1]+r*.42),r*.13,r*.14,'#ffffff',c)
            p.line([(X(-1.04),R(-1,.0)),(X(-.62),R(-.6,.76*h)),(X(0),R(0,1.04*h)),(X(.65),R(.6,.82*h)),(X(1.16),R(1.1,.28*h))],[.3*lash,lash,1.15*lash,1.2*lash,.35*lash],ink); p.line([(X(1.03),R(1,.35*h)),(X(.98),R(1,-.2*h)),(X(.72),R(.7,-.76*h))],[lash,.7*lash,.2*lash],ink)
            p.line([(X(-.5),R(-.5,-.92*h)),(X(0),R(0,-1.06*h)),(X(.55),R(.5,-.95*h))],[.15,.38*lash,.15],mixc(F['shade'],ink,.5))
        w=F['brow_w']; y=F['brow_row']+bd; q=F.get('brow_thick',2); B=lambda t:cx+s*(e['dx']+t*w/2); Y=lambda t:y-bt*t-.9*(1-t*t)+(s*1.1 if ex=='smirk' else 0)
        p.line([(B(-1.),Y(-1)),(B(-.3),Y(-.3)),(B(.4),Y(.4)),(B(1.05),Y(1.05))],[q,q*1.05,q*.8,q*.2],F['brow'])
        if F.get('blush'): p.disc((X(.35),e['row']+e['h']*1.05),e['w']*.32,e['h']*.2,mixc(F['skin'],F['blush'],.45))
    n=F['nose_row']; p.poly([(cx-.4,n-4.5),(cx+.5,n),(cx-2.6,n-.2)],F['shade'],False); p.line([(cx-1.6,n+.1),(cx+.2,n+.6)],[.15,.5,.2],mixc(F['shade'],ink,.35))
    m=F['mouth_row']; w=F['mouth_w']/2; L=mixc(F['shade'],ink,.6); lip=F.get('lip',F['shade'])
    if ex in('angry','surprised'):
        a,b,h=(1.05,.75,w*.95) if ex=='angry' else (.55,.6,w*.75); c=p.poly([(cx-w*a,m-h*.5),(cx,m-h*.62),(cx+w*a,m-h*.5),(cx+w*b,m+h*.6),(cx,m+h*.85),(cx-w*b,m+h*.6)],'#3a1614')
        p.poly([(cx-w*a,m+h*.95),(cx,m+h*.15),(cx+w*a,m+h*.95)],'#b5524c',True,c); p.poly([(cx-w*a,m-h*.75),(cx+w*a,m-h*.75),(cx+w*a*.86,m-h*.22),(cx-w*a*.86,m-h*.22)],'#f3f0ef',False,c)
        p.line([(cx-w*a,m-h*.5),(cx,m-h*.62),(cx+w*a,m-h*.5)],[.4,.7,.4],ink)
    else:
        g={'smirk':(.5,-1.7),'focused':(0,0),'calm':(-.3,-.3),'sad':(.9,.9)}.get(ex,(F.get('mouth_curve',.4),)*2); p.line([(cx-w,m+g[0]),(cx-w*.3,m),(cx+w*.3,m),(cx+w,m+g[1])],[.4,.7,.6,.4],L)
    p.line([(cx-w*.35,m+w*.55+1.2),(cx,m+w*.6+1.4),(cx+w*.35,m+w*.55+1.2)],[.1,.8,.1],lip)
    p.im.resize((p.im.width//SS,p.im.height//SS),3).save(f'{O}/face_{ex}.png')
for ex in F.get('expressions',['neutral','angry','focused','surprised','smirk','calm']): draw(ex)

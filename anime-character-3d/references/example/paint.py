"""Textures: cel masks lifted from the sheet, hand-drawn vector face, hair, shoes."""
import numpy as np, OpenImageIO as oiio, os
from build_geo import crom
HERE=os.path.dirname(os.path.abspath(__file__)); TEX=os.path.join(HERE,'tex'); os.makedirs(TEX,exist_ok=True)
def save(n,a):
    a=np.ascontiguousarray(np.clip(a,0,1).astype(np.float32)); p=os.path.join(TEX,n)
    b=oiio.ImageBuf(oiio.ImageSpec(a.shape[1],a.shape[0],a.shape[2],'uint8')); b.set_pixels(oiio.ROI(),a); b.write(p); return p
def hexc(h): return np.array([int(h[i:i+2],16)/255 for i in(1,3,5)])
SKIN,SKIN_S,SKIN_L='#ecb994','#c98b69','#4a2619'; OR,OR_S,OR_L='#cb5418','#8f3611','#3a1408'; INK='#1a100d'
def blur(a,n):
    k=np.hanning(2*n+3)[1:-1];k/=k.sum()
    for ax in(0,1): a=np.apply_along_axis(lambda v:np.convolve(np.pad(v,n,mode='edge'),k,'valid'),ax,a)
    return a
REFA=oiio.ImageBuf(os.environ['REF_PNG']).get_pixels(oiio.FLOAT)[:,:,:3]*255
UP=5
def shift(m,dx,dy): return np.roll(np.roll(m,dy,0),dx,1)
def erode(m,n):
    for _ in range(n): m=m&shift(m,1,0)&shift(m,-1,0)&shift(m,0,1)&shift(m,0,-1)
    return m
def fill(v,ok,it=70):
    v=np.where(ok,v,0.);w=ok.astype(float); ok=ok.copy()
    for _ in range(it):
        sv=sum(shift(v*w,a,b) for a,b in((1,0),(-1,0),(0,1),(0,-1)));sw=sum(shift(w,a,b) for a,b in((1,0),(-1,0),(0,1),(0,-1)))
        n=(~ok)&(sw>0); v[n]=(sv/np.maximum(sw,1e-6))[n]; w[n]=1; ok|=n
    return v
VIEWS=dict(front=(50,335),side=(360,500),back=(535,775)); ROWS=(140,812)
def seams(v,ln):
    x0,x1=VIEWS[v]; c=Canvas(x0,x1,*ROWS,UP,'#000000'); rr=np.arange(ln.shape[0])/UP+ROWS[0]
    m=lambda P,c0:[P,[(2*c0-x,y) for x,y in P]]
    if v=='front': L=[([(154,155),(160,165),(171,174),(190.5,179.5),(210,174),(221,165),(227,155)],.95)]+[(q,.95) for P in([(108,180),(119,197),(127,217),(131,238)],[(86.5,245),(108,250),(130,257.5)]) for q in m(P,190.5)]
    else: L=[([(620,154),(630,160),(654,161.5),(678,160),(688,154)],.95)]+[(q,.95) for P in([(573,181),(583,199),(590,218),(594,238)],[(551,247),(572,252),(593,259)]) for q in m(P,654)]
    y=376 if v=='front' else 384; w=(121,260) if v=='front' else (587,721); L.append(([(w[0]-4,y),((w[0]+w[1])/2,y+1),(w[1]+4,y)],.8))
    for P,t in L: c.stroke(P,[t]*4,'#ffffff')
    d=c.a[...,0]; ln=np.where((rr<200)[:,None],0,np.minimum(ln,1)); return np.maximum(ln,blur(d,1)*1.15)
def pantseams(v,ln):
    x0,x1=VIEWS[v]; c=Canvas(x0,x1,*ROWS,UP,'#000000')
    if v=='front': L=[([(192,388),(192,408),(191,430)],.7),([(209,390),(209,408),(204,417),(193,421)],.55),([(123,390),(121,402),(117,414)],.6),([(258,390),(260,402),(264,414)],.6)]
    else: L=[([(654,396),(654,412),(654,436)],.7)]+[(P,.4) for P in([(597,399),(598,420),(612,427),(627,420),(629,399)],[(711,399),(710,420),(696,427),(681,420),(679,399)])]
    for P,t in L: c.stroke(P,[t]*4,'#ffffff')
    return np.maximum(ln,blur(c.a[...,0],1)*1.1)
def masks():
    out={}
    for v,(x0,x1) in VIEWS.items():
        a=REFA[ROWS[0]:ROWS[1],x0:x1]; r,g,b=a[...,0],a[...,1],a[...,2]; rr=np.arange(ROWS[0],ROWS[1])[:,None]; xx=np.arange(x0,x1)[None,:]
        skin=(g>r*.62)&(r>120)&(r-b>30)&(r-b<130)&(b>55); warm=(r-b>25)
        near=skin.copy()
        n2=near.copy()
        for q_ in range(5):
            near=near|shift(near,1,0)|shift(near,-1,0)|shift(near,0,1)|shift(near,0,-1)
            if q_==1: n2=near.copy()
        near=np.where(rr<200,n2,near)
        for part in('shirt','pants','skin'):
            hem={'front':387,'side':384,'back':394}[v]
            if part=='skin':
                reg=near&warm&(rr>240); ok=erode(reg,2); sh=(222-r)/50; ln=np.where(rr>404,(150-r)/62,(84-r)/34)      # finger lines are brown, not black
            else:
                reg=warm&~near&((rr<hem-1) if part=='shirt' else (rr>hem+3)); ok=erode(reg,2); sh=(196-r)/62; ln=(102-r)/34
                if part=='shirt':          # nothing from inside the neck opening
                    if v=='front': ok&=~(rr<np.where(np.abs(xx-190.5)<30,158+18*np.sqrt(np.clip(1-((xx-190.5)/30)**2,0,1)),0))
                    if v=='back': ok&=~((rr<160)&(np.abs(xx-654)<30))
                    if v=='side': ok&=~((rr<172)&(xx>396)&(rr<153+(xx-398)*.36+4))
                if part=='pants': ok&=~((v=='side')&(rr>800))
            if part=='pants': ln=np.where((rr>776)|((rr>430)&(rr<456)&(np.abs(xx-dict(front=191,back=654,side=0)[v])<9)),0,ln)
            if part=='shirt': ln=np.where(rr>374,0,ln)
            if part=='shirt':
                sh=np.where(rr>376,sh*.4,sh)
                if v=='back': sh=np.where((rr<167)&(np.abs(xx-654)<46),0,sh)
                if v=='side': sh=np.where(rr<166,0,sh)
            sh=fill(np.clip(sh,-.3,1.3),ok);ln=fill(np.clip(ln,-.5,1.3),ok,3)
            if part!='skin':                  # areas hidden behind the arm: soft guess instead of smeared streaks
                sb=blur(sh,11); far=blur((~ok).astype(float),2); sh=sh*(1-far)+np.minimum(sb,.9)*far
            H,W=sh.shape
            def up(m):
                xi=np.clip((np.arange(W*UP)+.5)/UP-.5,0,W-1.001);yi=np.clip((np.arange(H*UP)+.5)/UP-.5,0,H-1.001);i=xi.astype(int);j=yi.astype(int);f=xi-i;g=(yi-j)[:,None]
                q=m[:,i]*(1-f)+m[:,i+1]*f; q=q[j]*(1-g)+q[j+1]*g; return blur(q,4)
            out[v,part]=np.stack([up(sh),up(ln)],-1)
            if part=='shirt' and v!='side': out[v,part][...,1]=seams(v,out[v,part][...,1])
            rp=os.path.join(HERE,f'ref_arm_{v}.png')
            if part=='skin' and os.path.exists(rp):            # shading warped from the arm sheet (arm_ref.py)
                q=oiio.ImageBuf(rp).get_pixels(oiio.FLOAT); ok_=q[...,2]>.5; out[v,part][ok_]=np.stack([blur(q[...,0],1)*.92,blur(q[...,1],1)],-1)[ok_]
            if part=='pants' and v!='side': out[v,part][...,1]=pantseams(v,out[v,part][...,1])
            save(f'mask_{part}_{v}.png',np.concatenate([out[v,part]*.6+.2,np.zeros((H*UP,W*UP,1))],-1))
    return out
# ---- vector drawing on a canvas addressed in sheet px
class Canvas:
    def __init__(s,x0,x1,y0,y1,k,bg):
        s.x0,s.y0,s.k=x0,y0,k; s.W,s.H=int((x1-x0)*k),int((y1-y0)*k); s.a=np.ones((s.H,s.W,3))*hexc(bg)
    def _mix(s,m,c,i0,j0): h,w=m.shape; q=s.a[j0:j0+h,i0:i0+w]; q+= (hexc(c)-q)*m[...,None]
    def _box(s,P,pad):
        P=(np.asarray(P,float)-[s.x0,s.y0])*s.k; lo=np.maximum(np.floor(P.min(0)-pad),0).astype(int); hi=np.minimum(np.ceil(P.max(0)+pad),[s.W,s.H]).astype(int); return P,lo,hi
    def poly(s,P,c,curve=True,clip=None,op=1):
        if curve: Q=np.asarray(P,float); n=len(Q); P=crom(np.vstack([Q[-2:],Q,Q[:2]]),(n+3)*10+1)[20:20+n*10]
        P,lo,hi=s._box(P,2)
        if (hi<=lo).any(): return
        S=3; X=(np.arange((hi[0]-lo[0])*S)+.5)/S+lo[0]; Y=(np.arange((hi[1]-lo[1])*S)+.5)/S+lo[1]; m=np.zeros((len(Y),len(X)),bool)
        A,B=P,np.roll(P,-1,0)
        for (x1,y1),(x2,y2) in zip(A,B):
            if y1==y2: continue
            rows=np.where((Y>=min(y1,y2))&(Y<max(y1,y2)))[0]
            if len(rows)==0: continue
            xi=x1+(Y[rows]-y1)*(x2-x1)/(y2-y1); m[rows]^=X[None,:]<xi[:,None]
        m=m.reshape(len(Y)//S,S,len(X)//S,S).mean((1,3))*op
        if clip is not None: m=m*clip[lo[1]:hi[1],lo[0]:hi[0]]
        s._mix(m,c,*lo); return m,lo,hi
    def mask(s,P,**k):
        t=s.a; s.a=np.zeros_like(t); s.poly(P,'#ffffff',**k); m=s.a[...,0].copy(); s.a=t; return m
    def stroke(s,P,w,c,op=1,clip=None):
        n=max(24,len(P)*14); P=crom(P,n); w=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(w)),w)*s.k/2
        P,lo,hi=s._box(P,w.max()+2); X,Y=np.meshgrid(np.arange(lo[0],hi[0])+.5,np.arange(lo[1],hi[1])+.5); d=np.full(X.shape,1e9)
        for i in range(n-1):
            a,b=P[i],P[i+1];ab=b-a; t=np.clip(((X-a[0])*ab[0]+(Y-a[1])*ab[1])/(ab@ab+1e-9),0,1)
            d=np.minimum(d,np.hypot(X-a[0]-t*ab[0],Y-a[1]-t*ab[1])-(w[i]+(w[i+1]-w[i])*t))
        m=np.clip(.5-d,0,1)*op
        if clip is not None: m=m*clip[lo[1]:hi[1],lo[0]:hi[0]]
        s._mix(m,c,*lo)
    def disc(s,c0,rx,ry,c,clip=None,op=1):
        t=np.linspace(0,2*np.pi,60)[:-1]; s.poly(np.stack([c0[0]+rx*np.cos(t),c0[1]+ry*np.sin(t)],1),c,False,clip,op)
FACE=(-46,46,40,160)
def E(*P):  # e_face zoom px -> front x / sheet row, landmark matched to the front view
    P=np.array(P,float).reshape(-1,2); y=np.interp(P[:,1],[0,215,430,870,1000,1300],[88,96.3,105.8,123.6,130.4,145.4]); return np.stack([(834+P[:,0]/16-875.75)*.678,y],1)
def mouth(c,ex):
    ln='#4f2a1e'; low=lambda y:c.stroke(E((590,y),(655,y+7),(712,y)),[.2,1.0,.2],SKIN_S)
    if ex=='neutral': c.stroke(E((490,1010),(560,990),(645,988),(740,990),(824,1010)),[.75,.62,.36,.62,.75],ln); low(1078)
    elif ex=='focused': c.stroke(E((468,1000),(560,1001),(650,1003),(740,1001),(832,1000)),[.6,.6,.4,.6,.6],ln); low(1078)
    elif ex=='calm': c.stroke(E((498,996),(590,997),(660,1002),(750,997),(842,996)),[.6,.6,.4,.6,.6],ln); low(1072)
    elif ex=='smirk': c.stroke(E((446,962),(490,980),(600,1000),(720,1002),(842,984)),[.8,.65,.55,.55,.6],ln); low(1074)
    elif ex=='angry':
        O=E((443,965),(480,918),(560,928),(645,934),(735,928),(822,914),(864,955),(852,1060),(790,1130),(650,1160),(518,1130),(452,1055)); c.poly(O,'#2a1210'); cl=c.mask(O)
        c.poly(E((500,1010),(645,1000),(806,1008),(800,1090),(720,1130),(580,1130),(508,1090)),'#b94c47',clip=cl); c.poly(E((585,1010),(645,1018),(715,1010),(690,1040),(645,1052),(605,1040)),'#93342f',clip=cl)
        c.stroke(E((480,1075),(540,1125),(650,1146),(760,1125),(828,1070)),[1.2,1.7,1.8,1.7,1.2],'#ece8e6',clip=cl); c.poly(E((488,925),(645,940),(820,920),(806,975),(645,994),(502,978)),'#f2efee',clip=cl)
        c.stroke(np.vstack([O,O[:1]]),[.5,.7,.6,.6,.6,.7,.6,.4,.45,.5,.45,.45,.5],INK); low(1200)
    elif ex=='surprised':
        O=E((486,1046),(530,985),(590,942),(645,948),(700,942),(752,985),(790,1046),(640,1052)); c.poly(O,'#3a1916'); cl=c.mask(O)
        c.poly(E((535,1012),(645,1000),(745,1012),(770,1060),(510,1060)),'#a9615a',clip=cl); c.poly(E((560,950),(645,955),(725,950),(735,984),(645,994),(548,984)),'#f0ebea',clip=cl)
        c.stroke(O[[7,0,1,2,3,4,5,6,7]],[.3,.9,.7,.6,.45,.6,.7,.9,.3],INK); low(1106)
def face(ex='neutral'):
    tall=ex=='surprised'; ey=lambda P:[(x,525+(y-525)*(1.42 if tall else 1)) for x,y in P]
    def by(P):
        o=[]
        for x,y in P:
            inner=np.clip((abs(x-645)-120)/420,0,1); y+= -92+30*inner if tall else 16*(1-inner) if ex=='angry' else 8*(1-inner) if ex=='focused' else 14 if ex=='calm' else 0; o.append((x,y))
        return o
    c=Canvas(*FACE,24,SKIN); k=.678/16
    import hair
    for P,w,p,v in [q for q in hair.FR if 360<q[0][-1][0]<1140]:            # shadow the fringe throws on the forehead
        Q=np.array([hair.Nf(x,y) for x,y in P]);Q=np.stack([Q[:,0]+.7,832-Q[:,1]+1.7],1); ww=w*.0678
        c.stroke(Q,[ww*.6,ww,ww*.85,ww*.45,.2],SKIN_S)
    for lid in(((165,240),(300,290),(440,385),(400,375),(300,345),(170,335)),((1180,245),(1040,300),(900,385),(960,360),(1060,335),(1180,335))):
        if not tall: c.poly(E(*by(lid)),SKIN_S)
    c.poly(E((480,430),(545,470),(560,520),(500,590),(490,520)),SKIN_S)
    if ex=='calm':
        c.stroke(E((112,418),(200,474),(330,500),(474,488)),[.5,1.15,1.1,.35],INK); c.stroke(E((846,489),(960,502),(1070,488),(1186,424)),[.35,1.1,1.15,.5],INK)
    for sg,wh,ir in() if ex=='calm' else((0,((112,372),(200,345),(330,345),(425,395),(474,465),(435,500),(330,523),(220,517),(165,470)),(322,424)),(1,((868,482),(895,425),(960,375),(1090,352),(1200,365),(1197,405),(1170,455),(1120,508),(1010,533),(905,523)),(1006,428))):
        W=E(*ey(wh)); c.poly(W,'#f4f3f5'); cl=c.mask(W)
        c.stroke(E(*ey(((130,385),(230,372),(340,375),(440,425)) if not sg else ((890,455),(960,400),(1080,382),(1190,392)))),[1.4]*2,'#b9bccb',clip=cl)
        C=E((ir[0],ir[1]-32*tall))[0]; z=.86 if tall else 1; q=lambda dx,dy:(C[0]+dx*z,C[1]+dy*z)
        c.disc(C,3.75*z,4.1*z,'#160e0d',cl); c.disc(q(0,.35),3.0*z,3.3*z,'#8a5f3c' if tall else '#4b3630',cl); c.disc(q(.1,1.5),2.1*z,1.8*z,'#c79a62' if tall else '#8a6a5c',cl); c.disc(q(0,.1),1.6*z,1.85*z,'#120a0a',cl)
        if not tall: c.poly([q(-4,-4.5),q(4,-4.5),q(4,-1.9),q(0,-1.3),q(-4,-1.9)],'#120b0a',False,cl)
        c.disc(q(-1.25,-1.15),.95,1.05,'#ffffff',cl); c.disc(q(1.45,1.7),.45,.5,'#e9d9d2',cl)
    I=INK; EE=E
    if ex=='calm': EE=lambda *P:E(*[(-900,430)]*len(P))
    elif tall: EE=lambda *P:E(*ey(P))
    c.stroke(EE((72,362),(130,352),(230,343),(340,348),(430,393),(480,458)),[.3,1.35,1.3,1.35,1.3,.35],I); c.stroke(EE((85,362),(130,420),(195,502)),[1.2,1.0,.25],I)
    c.stroke(EE((190,506),(300,524),(435,512)),[.3,.42,.2],'#6a4234')
    c.stroke(EE((862,475),(890,418),(960,370),(1080,350),(1180,353),(1248,376)),[.35,1.25,1.4,1.35,1.3,.3],I); c.stroke(EE((1236,372),(1200,430),(1130,512)),[1.1,1.0,.25],I)
    c.stroke(EE((900,528),(1010,540),(1135,516)),[.2,.42,.3],'#6a4234')
    for b in(((72,206),(180,220),(300,256),(430,318),(524,384),(517,414),(440,402),(330,338),(230,280),(150,246)),((1264,204),(1160,222),(1010,284),(870,356),(762,384),(774,416),(870,408),(960,368),(1080,304),(1190,248))): c.poly(E(*by(b)),I)
    c.stroke(E((790,455),(850,470)),[.2,.35,.1],'#8a5540')                                                   # frown creases
    c.poly(E((630,640),(641,760),(652,872),(612,852),(576,812),(602,765)),SKIN_S); c.stroke(E((622,835),(645,874)),[.2,.75,.3],'#7a4532'); c.stroke(E((692,846),(716,838)),[.35,.5,.2],'#9a5f47')

    mouth(c,ex)
    return save('face.png' if ex=='neutral' else f'face_{ex}.png',c.a)
def neck():
    K=12; H=lambda *P:np.stack([(np.array(P)[:,0]-277)/4,30+np.array(P)[:,1]/4],1)
    f=Canvas(-50,50,110,190,K,'#000000')   # R=shade G=line
    f.poly(H((120,300),(420,300),(362,440),(338,470),(305,503),(270,508),(243,545),(215,560),(195,570),(120,560)),'#ff0000')
    f.poly(H((318,470),(326,480),(312,560),(303,556)),'#ff0000')
    def L(P,w): f.stroke(H(*P),w,'#ffff00')
    L(((228,450),(243,505),(262,562)),[.1,.55,.5]);L(((326,480),(316,520),(306,556)),[.1,.5,.4]);L(((212,540),(238,546),(260,562)),[.1,.5,.4]);L(((306,556),(330,546),(356,546)),[.4,.5,.1])
    save('neck_front.png',f.a)
    s=Canvas(385,455,110,190,K,'#000000'); G=lambda *P:np.stack([370+np.array(P)[:,0]/12.,35+np.array(P)[:,1]/12.],1)
    s.poly(G((300,900),(1200,900),(1200,1190),(1010,1290),(900,1270),(790,1210),(690,1120),(640,1040),(590,1080),(545,1130),(500,1220),(300,1300)),'#ff0000'); s.stroke(G((640,1060),(760,1250),(900,1480)),[.2,.6,.4],'#ffff00')
    save('neck_side.png',s.a)
    b=Canvas(-50,50,110,190,K,'#000000'); z=[(-50,110),(50,110),(50,136),(18,140)]+[(x,137.5+(2.8 if i%2 else 0)) for i,x in enumerate(np.linspace(15,-15,11))]+[(-18,140),(-50,136)]
    b.poly(z,'#ff0000',False); save('neck_back.png',b.a)
def hairtex():
    W,H=256,1024; rng=np.random.RandomState(4); A=np.zeros((H,W*8,3)); x=(np.arange(W)+.5)/W; t=((np.arange(H)+.5)/H)[:,None]
    B,D,Lh,M=map(hexc,('#332824','#1c1412','#67554c','#433530'))
    for v in range(8):
        a=np.ones((H,W,3))*B
        def mix(m,c,o=1): a[:]=a+(c-a)*(np.clip(m,0,1)*o)[...,None]
        jag=sum(rng.uniform(.02,.06)*np.abs(((x*f+rng.rand())%1)*2-1) for f in(3,5,7)); lim=(.70,.72,.70,.72,.68,.72,.5,.3)[v]+jag*1.6
        mix((t-lim)*60+.5,D,.72); mix((.13+jag*.8-t)*50+.5,D,.55)                                    # root + tip in shade
        side=np.clip((x-.80-.05*np.sin(t*9))*70+.5,0,1); mix(np.broadcast_to(side,(H,W)),D,.4)
        for _ in range(3):                                                                              # strand lines converge on the tip
            c=rng.uniform(.12,.88); s0,s1=rng.uniform(0,.3),rng.uniform(.6,1); w=rng.uniform(.006,.013)*np.sin(np.clip((t-s0)/(s1-s0),0,1)*np.pi); mix((w-np.abs(x-c-.03*np.sin(t*5+c*9)))*170+.3*(w>0.001),D,.9)
        if v<4:
            for _ in range(7):
                c=rng.uniform(.18,.74); m=.33+rng.uniform(-.03,.03); l=rng.uniform(.05,.10); w=rng.uniform(.018,.05)*np.clip(1-np.abs(t-m)/l,0,1); mix((w-np.abs(x-c-(t-m)*.35))*120,Lh if rng.rand()<.6 else M,.85)
        else: mix((.03*np.clip(1-np.abs(t-.2)/.12,0,1)-np.abs(x-.4))*120,M,.7)
        A[:,v*W:(v+1)*W]=a
    A[:40,-16:]=hexc('#17100e'); return save('hair.png',A)
def shoetex():
    c=Canvas(0,110,-52,-8,16,OR); P=lambda *p:[(u,-h) for u,h in p]
    c.poly(P((-2,8),(112,8),(112,14.2),(80,15),(40,14.6),(-2,16)),OR_S); c.poly(P((-2,60),(60,60),(56,38),(40,33),(18,31),(-2,33)),OR_S)
    c.poly(P((28,8),(60,8),(56,17),(57,26),(47,33),(38,30),(40,20)),'#262020',False)
    c.poly(P((-2,24),(7,23.5),(7,29.5),(-2,30)),'#262020',False)
    sw=[(5,27),(20,23),(36,17.6),(48,15),(56,17.4),(58.8,25.8),(52.5,21.6),(45,20.5),(33,23),(18,27),(6,29.4)]   # side mark as drawn on the sheet
    c.poly(P(*sw),'#c3bfbd'); c.stroke(P(*sw[:6]),[.2,.45,.5,.55,.5,.3],INK); c.stroke(P(*sw[5:]),[.3,.45,.45,.45,.4,.2],INK)
    for l in(((60,8),(56,17),(57,26)),((47,35),(60,29),(72,23.5),(80,20.5),(82,16),(76,8)),((82,17),(92,15.5),(104,14.5)),((19,8),(17,18),(13,33))): c.stroke(P(*l),[.45]*3,OR_L)
    save('upper.png',c.a)
    s=Canvas(0,110,-16,0,16,'#f1f0f0'); s.poly([(-2,2),(112,2),(112,-3.4),(90,-5),(60,-3),(56,-6),(20,-5.2),(-2,-6)],'#d3d3da'); s.stroke([(-2,-10.7),(25,-9.6),(60,-8.6),(112,-9.4)],[.5]*4,'#8b8b97'); s.stroke([(-2,-.2),(112,-.2)],[1,1],'#77757f')
    save('sole.png',s.a)

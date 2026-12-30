import sys,os; C=os.path.dirname(os.path.abspath(__file__)); SKILL=os.environ.get('SKILL',os.path.expanduser('~/.claude/skills/anime-character-3d')); sys.path[:0]=[C,SKILL+'/scripts']
import bpy,json,math,numpy as np; bpy.ops.wm.read_factory_settings(use_empty=True)
import sdfkit as k, costumekit as K; from sdfkit import loft,smin,smax,cone,Grid,to_mesh,outline
from costumekit import material,plate,sheet,strip,curve,CLOTH,RED,GOLD,HAIR,BELT
k.configure(1.85,1515,520,0,1518); S=k.S; Z=k.Z0; K.W=C+'/work'; K.BOX=json.load(open(C+'/work/box.json')); K.SD=dict(np.load(C+'/work/sdf2d.npz'))
ONLY=[q for q in os.environ.get('ONLY','').split(',') if q]; want=lambda *n: not ONLY or any(a.startswith(q) for q in ONLY for a in n)
D=bpy.data.objects; INK=1.15
import pose; STAND=os.environ.get('POSE','drawn')=='stand'     # POSE=stand: straight stance, cloth hanging; default: as drawn
def add(ob,mat,ink=INK): ob.data.materials.clear(); ob.data.materials.append(mat); 
def fin(ob,mat,ink=INK): add(ob,mat); outline(ob,ink,even=False) if ink else None; print('built',ob.name,len(ob.data.vertices),flush=True); return ob
def T(rows,dep): # rows: row,xl,xr ; dep: row,yfront,yback  -> field
    a=np.array(rows,float); d=np.array(dep,float); yf=np.interp(a[:,0],d[:,0],d[:,1]); yb=np.interp(a[:,0],d[:,0],d[:,2]); return lambda g,off=0,p=2.2,sm=3,cap=True: loft(g,a[:,0],a[:,1]-k.X0-off,a[:,2]-k.X0+off,yf-off,yb+off,p=p,sm=sm,cap=cap)
def Tc(rows,cen,ratio=.96): # depth follows width around a centre line
    a=np.array(rows,float); c=np.array(cen,float); y=np.interp(a[:,0],c[:,0],c[:,1]); r=(a[:,2]-a[:,1])/2*ratio; return lambda g,off=0,p=2.1,sm=2.5,cap=True: loft(g,a[:,0],a[:,1]-k.X0-off,a[:,2]-k.X0+off,y-r-off,y+r+off,p=p,sm=sm,cap=cap)
torso0=T([(238,440,578),(246,372,604),(258,338,622),(270,330,640),(290,334,662),(330,362,660),(380,384,652),(430,403,644),(457,411,642),(480,417,641),(511,418,641),(529,428,641),(547,435,643),(565,430,645),(600,418,647),(625,428,636),(634,436,628)],
 [(238,-8,46),(246,-20,52),(262,-44,56),(290,-62,66),(350,-78,70),(400,-75,64),(450,-63,56),(500,-57,52),(545,-58,54),(600,-66,62),(640,-68,70)])
def torso(g,off=0):
    v=K.mask(g,'Vest'); return torso0(g,off)-4.5*np.clip(.5-v/2.5,0,1)*(g.y<10)
armL=Tc([(256,326,396),(270,311,404),(300,307,412),(340,310,414),(372,307,414),(400,303,410),(430,300,399),(467,296,385),(488,281,374),(505,276,372),(522,281,366),(540,276,368),(557,275,365),(590,279,357),(630,287,347),(665,291,342),(690,293,343),(704,296,346)],[(256,6),(500,8),(700,-46)])
def cap(base,top,bot,o0,o1): # armour plate hugging a limb: bot=(col,row,col,row) lower edge
    def f(g):
        lo=Z-(bot[1]+(g.x+k.X0-bot[0])*(bot[3]-bot[1])/(bot[2]-bot[0])); u=np.clip((Z-top-g.z)/np.maximum(Z-top-lo,1),0,1); return smax(smax(base(g)-(o0+(o1-o0)*u**1.5),lo-g.z,1.2),g.z-(Z-top),2)
    return f
padL1=cap(armL,254,(298,376,414,352),3,8); padL2=cap(armL,330,(290,428,412,392),1.5,9)
armR=Tc([(286,628,684),(300,622,688),(330,618,688),(360,616,690),(400,618,690),(440,620,694),(485,624,697),(503,626,703),(521,632,701),(540,640,708),(560,648,720),(580,654,727),(611,658,731),(647,676,736),(683,697,741),(705,702,745),(722,705,746)],[(286,12),(500,16),(722,-34)])
padR1=cap(armR,286,(640,380,692,390),2,3); padR2=cap(armR,360,(640,425,698,450),0,3)
legL=T([(596,424,560),(660,410,570),(720,402,577),(760,402,564),(830,398,533),(860,395,520),(950,378,498),(1000,368,486),(1040,345,468),(1070,332,455),(1100,334,452),(1120,338,434),(1136,346,424)],[(596,-62,60),(700,-66,72),(860,-62,62),(1000,-60,56),(1070,-62,58),(1136,-42,42)])
legR=T([(596,520,649),(660,530,663),(720,560,676),(760,558,682),(860,553,683),(950,562,684),(1000,566,684),(1040,576,687),(1080,567,692),(1108,570,691),(1120,580,684),(1136,586,680)],[(596,-62,60),(700,-66,72),(860,-64,62),(1000,-60,56),(1070,-62,58),(1136,-42,42)])
pants=lambda g,off=0: smin(legL(g,off),legR(g,off),7)
bootL=T([(1096,336,426),(1113,322,434),(1131,319,434),(1160,317,428),(1200,307,421),(1250,303,401),(1300,304,382),(1329,303,370),(1350,290,371),(1368,289,373),(1385,286,365),(1400,287,364),(1420,291,358)],[(1096,-52,50),(1131,-60,56),(1200,-52,62),(1260,-44,60),(1329,-36,38),(1355,-42,44),(1420,-36,40)])
bootR=T([(1100,586,683),(1120,577,688),(1150,574,691),(1200,579,690),(1250,592,690),(1300,608,687),(1325,612,689),(1350,606,694),(1372,615,706),(1390,613,703),(1420,620,706)],[(1100,-52,50),(1131,-60,56),(1200,-52,62),(1260,-44,60),(1329,-36,38),(1355,-44,44),(1420,-38,40)])
SW,SWR=88,-34                                              # px his right hand swings out, so it hangs clear of the coat
def swing(P,SW=SW): t=np.clip((Z-P[:,2]-320)/420,0,1.3); o=np.zeros_like(P); o[:,0]=-SW*t**1.25; return o
swingR=lambda P: swing(P,SWR)                       # and the other arm a little
if STAND: swing,swingR=pose.armL,pose.armR
up,lg,bt,ft=(pose.upper,pose.pants,dict(L=pose.legL,R=pose.legR),pose.footL) if STAND else (None,None,dict(L=None,R=None),None)
def shoe(heel,yaw,L=205,w=1.):     # local frame: u heel->toe, v across, w up
    a=math.radians(yaw); dx,dy=math.sin(a),-math.cos(a)
    def loc(g): x,y=g.x-(heel[0]-k.X0),g.y-heel[1]; return x*dx+y*dy,(x*-dy+y*dx)/w,g.z-(Z-1516)
    I=lambda u,A:np.interp(u/L,*zip(*A)); WD=[(-.05,3),(0,16),(.04,27),(.12,33),(.3,35),(.5,38),(.7,46),(.84,42),(.94,29),(.99,13),(1.03,3)]
    def upper(g,off=0):
        u,v,h=loc(g); H=I(u,[(0,120),(.38,120),(.48,96),(.6,72),(.75,56),(.88,46),(.96,36),(1,24)])+off; Wd=np.maximum(I(u,WD)-3+off,.5); kk=np.clip((h-14)/np.maximum(H-14,1),0,1.5); q=I(u,[(0,6),(.4,5),(.6,2.6),(1,2.2)]); tp=1-I(u,[(0,.02),(.4,.05),(.6,.3),(1,.12)])*np.clip(kk,0,1)
        d=((np.abs(v)/(Wd*tp))**2.4+kk**q)**(1/2.4)-1; return smax(smax(d*np.minimum(Wd,24),np.maximum(-u-off+.04*h,u-L*.985-off),4),14-h,1)
    def sole(g,off=0,part=None):
        u,v,h=loc(g); Wd=np.maximum(I(u,WD)+off,.5); d=smax((np.abs(v)/Wd-1)*np.minimum(Wd,20),np.maximum(-u-off,u-L-off),3); top=np.interp(u/L,[.25,.31],[36,22])+off*.2; bot=I(u,[(0,0),(.9,0),(1,5)]); d=smax(smax(d,h-top,2),bot-h,1.5)
        arch=smax(smax(np.abs(u-.36*L)-.06*L,h-11,2),-h-9,1); d=d if part else smax(d,-arch,1.5)
        if part: d=smax(d,np.maximum(6-h,h-np.interp(u/L,[.25,.31],[32,19])),1)       # one unbroken band
        return d
    return upper,sole
sL=shoe((327,54),-6,205,1.17); sR=shoe((634,34),50,200,1.0)
def G(x0,x1,r0,r1,y0,y1,h): return Grid((x0-k.X0,y0,Z-r1),(x1-k.X0,y1,Z-r0),h)
black=lambda n,t=None,**a: material(n,CLOTH,t,**{'noise':.6,**a})
if want('Torso'):
    g=G(310,690,205,632,-100,90,1.5); fin(K.move(to_mesh('Torso',g,torso(g),6),up),black('Torso','Torso',rest=True))
    g=G(445,570,190,275,-62,66,1.); base=T([(190,466,548),(222,463,551),(250,455,560),(275,440,575)],[(190,-36,34),(222,-40,36),(250,-46,44),(275,-52,50)]); top=Z-(205+17*np.clip(-(g.y-20)/56,0,1)); rr=Z-g.z
    d=smax(smax(base(g),-base(g,-5,cap=False),1.5),g.z-top,2); d=smax(d,-np.maximum(np.abs(g.x-5-(rr-222)*.06)-np.clip((266-rr)*.17,0,8),g.y),1.5); fin(to_mesh('NeckGuard',g,d,3),black('NeckGuard','Torso'))
if want('Sash'):
    tb=lambda g:torso0(g); s=[]
    s.append(fin(K.move(plate('Sash','Sash',tb,3.,.25,5.,depth=(-100,10),h=1.),up),material('Sash',RED,'Sash',rest=True)))
    s.append(fin(K.move(plate('Strap','Strap',tb,5.,.2,7.,depth=(-100,86),h=1.1,rings=[(345,248,655,372,15)],ringt=4.),up),material('Strap',BELT,'Strap',noise=.6,rest=True)))
    s.append(fin(plate('Belt1','Belt1',tb,5.,.2,7.,depth=(-84,76),h=1.1,rings=[(432,553,646,562,13)],ringt=3.5),material('Belt1',RED,'Belt1',noise=.6)))
    s.append(fin(plate('Belt2','Belt2',lambda g:torso0(g,2.),6.,.2,9.,depth=(-90,84),h=1.1,rings=[(422,587,644,566,11)],ringt=4.),material('Belt2',BELT,'Belt2',noise=.6)))
    s.append(fin(plate('Belt3','Belt3',lambda g:np.minimum(pants(g),torso0(g)),4.,.2,6.,depth=(-90,20),h=1.1),material('Belt3',RED,'Belt3')))
if want('Arm'):
    g=G(262,426,246,712,-105,75,1.35); d=np.minimum(np.minimum(armL(g),padL1(g)),padL2(g)); fin(K.move(to_mesh('Arm_L',g,d,4),swing),black('ArmL','ArmL',rest=True))
    g=G(608,760,278,730,-90,75,1.3); d=np.minimum(np.minimum(armR(g),padR1(g)),padR2(g)); fin(K.move(to_mesh('Arm_R',g,d,4),swingR),black('ArmR','ArmR',rest=True))
if want('Pants'):
    g=G(322,702,590,1142,-90,96,1.7); f=pants(g); fin(K.move(to_mesh('Pants',g,f,6),lg),K.material('Pants',CLOTH,'LegLR',noise=.6,rest=True))
if want('Boot'):
    for n,f,x0,x1 in(('L',bootL,276,446),('R',bootR,564,716)): g=G(x0,x1,1088,1428,-76,78,1.3); d=f(g); d=smax(d,-np.maximum(f(g,-5,cap=False),Z-1125-g.z),1.5); fin(K.move(to_mesh('Boot_'+n,g,d,4),bt[n]),black('Boot'+n,'Boot'+n,rest=True))
if want('Shoe'):
    for n,(u,s),b in(('L',sL,(246,368,-168,72)),('R',sR,(600,806,-130,80)))[:1 if STAND else 2]:
        g=G(b[0],b[1],1392,1520,b[2],b[3],1.2); fin(K.move(to_mesh('Shoe_'+n,g,u(g),4),ft),black('Shoe'+n,'Shoe'+n,front=(.32,.38),rest=True)); fin(K.move(to_mesh('Sole_'+n,g,s(g),2),ft),material('Sole'+n,CLOTH,noise=.5,rest=True),.9)
    if STAND: [K.mirror(D[a+'_L'],a+'_R',pose.AX) for a in('Shoe','Sole')]                     # same shoe on both feet
OL=json.load(open(C+'/work/outlines.json')); sm=lambda a,b,v:np.clip((v-a)/(b-a),0,1)
XL=[(575,430),(603,404),(700,345),(800,285),(860,200),(960,60),(1045,-2),(1400,-30)]; XR=[(575,643),(603,650),(700,674),(850,702),(950,745),(1050,845),(1150,952),(1270,1004),(1400,1014)]
def side(x,z): a,b=curve(z,XL),curve(z,XR); u=np.clip((x+k.X0-a)/(b-a),0,1); el=curve(z,[(575,8),(700,14),(1050,45),(1400,60)]); er=curve(z,[(575,4),(800,6),(1200,30),(1400,40)]); return u,el*(1-u)+er*u
XLb=[(238,420),(258,362),(300,374),(360,384),(440,392),(520,402),(575,405),(603,404)]+XL[2:]; XRb=[(238,600),(262,630),(284,650),(360,645),(440,640),(520,644),(575,645),(603,650)]+XR[2:]
if STAND: XLb,XRb=pose.CXL,pose.CXR; OL['CoatBack']=pose.CAPE
def sideb(x,z):
    a,b=curve(z,XLb),curve(z,XRb); u=np.clip((x+k.X0-a)/(b-a),0,1); ue=[(225,24),(240,36),(262,58),(290,71),(350,74),(450,66),(560,42),(640,20),(720,14)]; el=curve(z,ue+[(1050,45),(1400,60)]); er=curve(z,ue+[(800,8),(1200,30),(1400,40)])
    if STAND: el=er=curve(z,ue[:-2]+[(640,30),(760,34),(1050,50),(1400,66)])
    return u,el*(1-u)+er*u
def yback(x,z): u,e=sideb(x,z); D_=curve(z,[(225,6),(262,8),(350,14),(450,20),(575,44),(640,68),(760,112),(1000,175),(1400,238)]); D_=curve(z,[(225,6),(262,8),(350,14),(450,20),(575,44),(640,58),(760,72),(1000,78),(1400,92)]) if STAND else D_; ex=curve(z,[(575,.5),(760,.62),(1100,.85),(1400,.9)]); am=curve(z,[(575,0),(680,0),(900,9),(1350,17)]); return e+D_*np.sin(np.pi*u)**ex+am*np.sin(u*30+1.5*np.sin(u*9+z*.004))
def yfront(x,z): u,e=side(x,z); D_=curve(z,[(575,70),(640,84),(760,98),(900,104),(1100,80),(1400,60)]); am=curve(z,[(575,0),(680,1),(900,8),(1350,14)]); return e-6-D_*np.sin(np.pi*np.clip(u,0,.6))**curve(z,[(575,.5),(760,.62),(1100,.9),(1400,1)])+am*np.sin(u*34+2)
if want('Gold'):
    P=[]; mk=lambda n,*a,**b: P.append((plate(n,n,*a,**b),n))
    mk('GoldVest',lambda g:torso(g),2.,.5,5.,depth=(-100,20)); mk('Brooch',lambda g:torso0(g,5.),4.,.75,13.,depth=(-120,10),h=.75); mk('GoldBelt',lambda g:torso0(g,9.),2.5,.5,7.,depth=(-100,10),h=.75)
    pl=lambda g:np.minimum(np.minimum(armL(g),padL1(g)),padL2(g)); pr=lambda g:np.minimum(np.minimum(armR(g),padR1(g)),padR2(g))
    mk('GoldShL',lambda g:np.minimum(pl(g),torso0(g))+1e3*(g.z<Z-382),3.,.35,7.,depth=(-80,75),y1=80,bars=[('h',-1,350,356,6,-34,44)]); P.append((plate('GoldShL2','GoldShL',lambda g:pl(g)+1e3*(g.z>Z-382),3.,.35,6.,depth=(-80,75),y1=80,bars=[('h',-1,350,404,4,-34,44)]),'GoldShL')); mk('GoldShR',lambda g:np.minimum(pr(g),torso0(g)),3.,.35,7.,depth=(-60,80),y1=90,bars=[('h',1,662,299,5,-14,42),('h',1,662,371,5,-14,42)])
    cy=lambda T,o:(lambda g:curve(g.z,T)-o)
    mk('GoldBrL',armL,2.5,.45,6.,y1=cy([(256,6),(500,8),(700,-46)],6),depth=(-100,40),rings=[(272,549,367,566,8),(288,690,345,686,8)],ringt=3.,bars=[('v',-1,322,585,672,lambda g:curve(g.z,[(256,6),(500,8),(700,-46)])-11,5)])
    mk('GoldBrR',armR,2.5,.45,6.,y1=cy([(286,12),(500,16),(722,-34)],6),depth=(-80,50),rings=[(652,618,731,592,7),(700,713,748,704,7)],ringt=3.,ext=(12,20))
    for q,r1,r2 in(('L',(316,1131,436,1152,7),(284,1396,367,1396,8)),('R',(572,1152,693,1156,7),(611,1396,706,1380,8))):
        f=bootL if q=='L' else bootR; mk('GoldBt'+q,f,3.,.45,7.,depth=(-84,76),rings=[r1],ringt=3.,ext=(10,10 if q=='L' else 20)); P.append((plate('GoldBt2'+q,'GoldBt'+q,lambda g:f(g,2)+1e3*(g.z>Z-1335),3.,.45,7.,depth=(-84,70),rings=[r2],ringt=3.,ext=(10,10 if q=='L' else 20)),'GoldBt'+q))
    for q,(u,s),b in(('L',sL,(244,370,-170,74)),('R',sR,(598,808,-132,82)))[:1 if STAND else 2]:
        g=G(b[0],b[1],1470,1520,b[2],b[3],1.); P.append((to_mesh('GoldSole'+q,g,s(g,3.2,1),2),None)); mk('GoldSo'+q,lambda g:u(g)+1e3*(g.z<Z-1478),2.,.4,5.,depth=(-172 if q=='L' else -134,30),y1=-20)
    cb=lambda g:g.y-yback(g.x,g.z)-2.6; P.append((plate('GoldCapeV','CapeV',cb,2.,.5,5.,y1=400,depth=(20,130),h=1.),None)); P.append((plate('GoldEmblem','Emblem',cb,2.5,.6,8.,y1=400,depth=(40,130),h=.75),'Emblem'))
    WH={'GoldBrL':swing,'GoldShL':swing,'GoldBrR':swingR,'GoldShR':swingR,'GoldVest':up,'Brooch':up,'GoldBtL':bt['L'],'GoldBt2L':bt['L'],'GoldBtR':bt['R'],'GoldBt2R':bt['R'],'GoldSoleL':ft,'GoldSoL':ft}
    for o,n in P: K.move(o,next((f for a,f in WH.items() if o.name.startswith(a)),None)); o.data.materials.clear(); o.data.materials.append(material('G_'+o.name,GOLD,n,noise=0,front=(.35,.45),rest=True,face=1 if n=='Emblem' else -1))
    if STAND: P+=[(K.mirror(o,o.name[:-1]+'R',pose.AX),n) for o,n in list(P) if o.name.startswith('GoldSo')]
    o=K.join('Gold',[o for o,_ in P]); outline(o,.9,even=False); print('built Gold',len(o.data.vertices),flush=True)
if want('Coat'):
    ln=dict(border='#7d1a22',bw=15)
    sheet('CoatBack',OL['CoatBack'],yback,flow=lambda x,z:np.stack([sideb(x,z)[0]*7,0*x,z*.0016],1),mats=(material('Lining',RED,'Lining' if STAND else 'CoatBack',front=(.02,.1)),material('CoatOut',CLOTH,'Cape',fold=True,face=1,front=(.02,.1),border='#7d1a22',bw=7)),ink=INK)
    sheet('CoatFront',pose.PANEL if STAND else OL['CoatFront'],pose.front_y if STAND else yfront,mats=(material('PanelOut',CLOTH,'Panels' if STAND else 'CoatFront',**(dict(front=(-1.,-.9)) if STAND else {**ln,'front':(.02,.1)})),material('PanelIn',RED)),ink=INK)
    if not STAND:                                     # the blown sash end only belongs to the windy pose
        _x=lambda z:swing(np.stack([0*z,0*z,z],1))[:,0]
        sheet('Ribbon',[(x+float(_x(np.array([Z-y]))[0]),y) for x,y in OL['Ribbon']],lambda x,z:3+(-232-(x-_x(z)))*.55+9*np.sin((Z-z)*.03+x*.03),step=7,mats=(material('Ribbon',RED,'Ribbon',front=(.02,.1),rest=True),material('RibbonB',RED,noise=.5)),ink=INK)
        o=D['Ribbon']; K.move(o); q=np.empty(len(o.data.vertices)*3,np.float32); q_=o.data.attributes['rest'].data; q_.foreach_get('vector',q); q=q.reshape(-1,3); q[:,0]-=_x(q[:,2]/S)*S; q_.foreach_set('vector',q.ravel())
LX=[(596,520),(660,530),(720,560),(860,553),(950,562)]; RX=[(596,651),(660,665),(720,678),(860,685),(950,686)]
def hug(x,z): a,b=curve(z,LX),curve(z,RX); u=(x+520-(a+b)/2)/((b-a)/2); return -68*np.sqrt(np.clip(1-u*u,0,1))-7+16*np.clip(u-1,0,2)      # lie on the thigh
if want('Coat'): sheet('CoatRight',pose.SIDE if STAND else OL['CoatRight'],hug,step=6,mats=(material('RightOut',CLOTH,'Panels' if STAND else 'CoatRight',front=(-1.,-.9) if STAND else (.02,.1)),material('RightIn',RED)),ink=INK)
if want('Collar'):
    c=[((592,292,-66),(645,204,-34)),((604,262,-18),(612,194,14)),((580,240,30),(585,186,52)),((516,230,54),(516,176,74)),((452,234,36),(455,171,56)),((420,240,2),(415,179,18)),((418,232,-24),(381,187,-26)),((490,279,-68),(437,196,-54))]
    o=strip('Collar',c,nu=90,sharp=(1,6),thick=3.,mats=(material('CollarIn',RED,'Collar',front=(.02,.1),rest=True),material('CollarOut',CLOTH,'Collar',front=(.02,.1),rest=True,border='#7d1a22',bw=6)),ink=INK); K.move(o,up)
if want('Head'):
    info=np.load(C+'/work/headinfo.npz'); Sh,Zh=float(info['S']),float(info['Z0'])
    with bpy.data.libraries.load(C+'/work/head.blend') as (a,b): b.objects=[n for n in a.objects if not n.startswith(('Ear','Arm'))]
    with bpy.data.libraries.load(SKILL+'/assets/heads/stern_young_man.blend') as (a,b): b.objects=['Ear_R','Ear_L']
    with bpy.data.libraries.load(C+'/work/head.blend') as (a,b): b.objects=['Arm_R','Arm_L']
    HANDS=dict(zip(('Arm_R','Arm_L'),b.objects))
    for o in list(D):
        if o.type=='MESH' and not o.users_collection: bpy.context.scene.collection.objects.link(o)
    def put(o,c0,s,c1): # his units -> this picture
        P=np.empty(len(o.data.vertices)*3); o.data.vertices.foreach_get('co',P); P=(P.reshape(-1,3)/Sh-c0)*s+c1; o.data.vertices.foreach_set('co',(P*S).ravel()); o.data.update(); return P
    kk=1.90; h0=np.array([0,0,Zh-145.75]); h1=np.array([-3,-2,Z-216.])
    for n in('Head','Neck','Hair','HairCap','Strand','Ear_R','Ear_L'):
        o=D[n]; o.parent=None; o.modifiers.clear() if n in('Ear_R','Ear_L') else None; o.matrix_world.identity(); P=put(o,h0,[kk]*3,h1)
        if n=='Head':
            li=np.empty(len(o.data.loops),int); o.data.loops.foreach_get('vertex_index',li); x0,x1,y0,y1=info['face']; q=(P-h1)/kk+h0; uv=np.stack([(q[:,0]-x0)/(x1-x0),1-(Zh-q[:,2]-y0)/(y1-y0)],1); uv[q[:,1]>19]=.02
            for l in list(o.data.uv_layers): o.data.uv_layers.remove(l)
            o.data.uv_layers.new(name='UVMap').data.foreach_set('uv',uv[li].ravel())
            def im(n,f):
                m=bpy.data.materials.new(n); m.use_nodes=True; m.use_backface_culling=True; m.use_fake_user=True; Nn,L=m.node_tree.nodes,m.node_tree.links; Nn.clear(); t=Nn.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(f); e=Nn.new('ShaderNodeEmission'); u=Nn.new('ShaderNodeOutputMaterial'); L.new(t.outputs[0],e.inputs[0]); L.new(e.outputs[0],u.inputs[0]); return m
            mats={e:im('Face' if e=='' else 'Face'+e,C+f'/work/tex_face/face{e}.png') for e in('','_angry','_calm','_focused','_smirk','_surprised')}; fin(o,mats[''],.95)
        elif n=='Neck':
            t=np.clip((Z-P[:,2]-198)/30,0,1); P[:,0]=-3+np.clip(P[:,0]+3,-42,42)*(1-.36*t*t*(3-2*t)); o.data.vertices.foreach_set('co',(P*S).ravel()); o.data.update()
            import bmesh; bm=bmesh.new(); bm.from_mesh(o.data); bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z<(Z-262)*S or (v.co.y>6*S and v.co.z<(Z-222)*S)],context='VERTS'); bm.to_mesh(o.data); bm.free(); fin(o,k.flat_material('NeckSkin','#cd9573'),1.)
        elif n in('Hair','Strand'):
            q=P-np.array([-3,10,Z-105.]); q/=np.linalg.norm(q,axis=1)[:,None]; o.data.attributes.new('hn','FLOAT_VECTOR','POINT').data.foreach_set('vector',q.astype(np.float32).ravel()); fin(o,material(n,HAIR,'Hair',noise=0,nattr='hn',front=(.22,.42),wrap=dict(side=('Hair_side',1.9,-2,Z-216.,145.75),back=('Hair_back',1.9,-3,Z-216.,145.75))),.95 if n=='Hair' else .5)
        elif n=='HairCap':
            q=P.copy(); w=np.clip(1-np.maximum(np.abs(P[:,0]-21)-9,0)/8,0,1)*(P[:,1]<-30); q[:,2]+=w*np.maximum((Z-84)-P[:,2],0); o.data.vertices.foreach_set('co',(q*S).ravel()); add(o,k.flat_material('HairCap','#0f0c0c'))
        else: m=[q for q in o.data.materials if not q.name.startswith('Outline')][0]; fin(o,m,.7)
    for n,c0,s,c1,t in(('Arm_R',(-103.5,-12,Zh-404),(2.55,2.2,2.2),(333-520,-54,Z-695),'HandL'),('Arm_L',(103.5,-12,Zh-404),(1.95,2.2,2.2),(729-520,-42,Z-718),'HandR')):
        o=HANDS[n]
        P=put(o,np.array(c0),np.array(s),np.array(c1)); w=np.clip((P[:,2]-c1[2]+30)/30,0,1); P[:,:2]=np.array(c1[:2])+(P[:,:2]-np.array(c1[:2]))*(1-(.30 if t=='HandR' else .1)*w)[:,None]; o.data.vertices.foreach_set('co',(P*S).ravel()); o.data.update(); import bmesh; bm=bmesh.new(); bm.from_mesh(o.data); bmesh.ops.delete(bm,geom=[v for v in bm.verts if v.co.z>(c1[2]+3)*S],context='VERTS'); bm.to_mesh(o.data); bm.free(); o.name='Hand_'+t[-1]; K.move(o,swing if t=='HandL' else swingR); fin(o,black(t,t,front=(.1,.3),rest=True),1.)
bpy.ops.object.select_all(action='DESELECT')
bpy.ops.wm.save_as_mainfile(filepath=C+'/work/model.blend')

json.dump(dict(faces=dict(Torso=26000,NeckGuard=5000,Sash=5000,Strap=5000,Belt1=5000,Belt2=5000,Belt3=4000,Arm=22000,Pants=26000,Boot=14000,Shoe=9000,Sole=4000,Gold=54000,Head=24000,Neck=4000,Hair=62000,Hand=14000),
 bake=dict(Torso=2048,NeckGuard=1024,Sash=1024,Strap=1024,Belt1=1024,Belt2=1024,Belt3=512,Arm=2048,Pants=2048,Boot=1024,Shoe=1024,Sole=512,Gold=2048,Hair=2048,Hand=1024,CoatBack=2048,CoatFront=2048,CoatRight=1024,Ribbon=1024,Collar=1024,Strand=256),image='JPEG'),open(C+'/work/export.json','w'))

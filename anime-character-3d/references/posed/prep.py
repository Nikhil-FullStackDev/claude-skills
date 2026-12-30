"""System Python. One posed illustration -> part masks, cleaned textures, trim masks, coat outlines."""
import numpy as np, json, os
from PIL import Image, ImageDraw
from scipy import ndimage as nd
SKILL=os.environ.get('SKILL',os.path.expanduser('~/.claude/skills/anime-character-3d')); os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs('work',exist_ok=True)
im=Image.open('sheet.png').convert('RGB'); a=np.asarray(im).astype(int); H,W=a.shape[:2]; r,g,b=a[...,0],a[...,1],a[...,2]; mx=a.max(2)
def poly(*P): i=Image.new('L',(W,H)); ImageDraw.Draw(i).polygon([tuple(p) for p in P],fill=1); return np.asarray(i)>0
gold=(r-b>42)&(g-b>18)&(r-g>8)&(r-g<75)&(r>85)&(g>b*1.25)&(g>r*.6)
red=(r-g>28)&(r>g*2.0)&(abs(g-b)<30)&~gold
skin=(r>150)&(r-b>25)&(r-b<100)&(g>r*.6)&(b>r*.48)
sky=(b>r+25)|((r>g)&(mx>120)&(r-b<60)&~red&~skin&~gold)
yy,xx=np.mgrid[:H,:W]
P=dict(   # coarse windows; the drawn silhouette does the rest
 ArmL=poly((285,235),(395,262),(412,300),(414,390),(396,437),(385,470),(380,560),(372,640),(350,700),(284,700),(262,560),(262,480)),
 ArmR=poly((662,284),(700,284),(704,470),(735,560),(752,715),(698,722),(650,612),(643,540),(640,440),(646,360)),
 HandL=poly((286,676),(345,690),(376,735),(376,778),(350,801),(288,790)),
 HandR=poly((698,712),(750,712),(764,780),(735,822),(694,812)),
 Torso=poly((330,256),(420,226),(480,205),(560,205),(610,255),(690,292),(690,320),(662,320),(646,360),(640,440),(640,530),(648,612),(560,612),(415,612),(425,540),(400,500),(396,437),(414,390),(412,300),(395,262)),
 LegL=poly((400,600),(580,600),(578,740),(548,840),(505,940),(480,1040),(458,1108),(435,1122),(320,1122),(328,1030),(362,985),(378,900),(400,830)),
 LegR=poly((545,600),(655,600),(690,760),(690,1040),(696,1100),(688,1124),(570,1124),(562,1070),(555,960),(545,830)),
 BootL=poly((315,1095),(438,1110),(425,1230),(378,1320),(376,1385),(366,1412),(280,1412),(284,1330),(300,1300)),
 BootR=poly((570,1100),(692,1100),(692,1330),(708,1375),(700,1412),(606,1412),(604,1340),(608,1310),(585,1230)),
 ShoeL=poly((280,1375),(368,1375),(362,1528),(250,1528),(252,1490)),
 ShoeR=poly((606,1385),(708,1375),(740,1430),(802,1480),(802,1514),(606,1504)),
 Hair=poly((400,0),(615,0),(612,120),(592,132),(575,120),(570,140),(562,118),(556,118),(551,84),(530,84),(524,119),(521,118),(514,130),(508,118),(497,125),(490,112),(478,112),(470,120),(463,134),(450,120),(425,135),(415,130)))
fig=(gold|red|skin|(mx<92)|((r>=b-6)&(mx<115)))&~sky
wide=nd.binary_dilation(np.any([p for p in P.values()],0),iterations=2)
fig=nd.binary_opening(nd.binary_closing(fig,iterations=2))
M={}
for n,p in P.items():
    m=fig&p; l,k=nd.label(m); z=nd.sum(m,l,range(1,k+1)); m=l==1+np.argmax(z); m=nd.binary_fill_holes(nd.binary_closing(m,iterations=4)); M[n]=m
T={}
for n,m in M.items():
    rr=np.where(m.any(1))[0]; T[n]=[[int(y),int(np.where(m[y])[0].min()),int(np.where(m[y])[0].max())+1] for y in rr[::6]]
json.dump(T,open('work/rows.json','w'))
BASE=dict(Coat=(74,14,20),Lin=(74,14,20),Sash=(131,33,41),Belt1=(84,22,28),Belt2=(48,26,28),Belt3=(120,28,36),Strap=(66,34,38),Ribbon=(131,33,41),Collar=None,Gold=(176,136,62),Brooch=None,Hair=(36,31,29),CoatFront=(27,25,29),CoatRight=(120,28,36))
PLATES=None
def tex(n,ok,up=3,box=None):
    if n.startswith('GoldBr'): ok=nd.binary_opening(ok&(r>=128),np.ones((3,3)))       # lone rim pixels (gold blended with background) would become grey spots
    ok=ok&(gold|red|skin|(mx<100)|(n.startswith(('Gold','Br'))))&~(b>r+12)           # keep ok pixels, extend them outward, enlarge
    ys,xs=np.where(ok); x0,x1,y0,y1=(max(xs.min()-24,0),min(xs.max()+24,W),max(ys.min()-24,0),min(ys.max()+24,H)) if box is None else box
    i=nd.distance_transform_edt(~ok,return_distances=False,return_indices=True); q=a[tuple(i)].astype(float); s=np.stack([nd.gaussian_filter(q[...,c],3) for c in range(3)],-1); dd=nd.distance_transform_edt(~ok)[...,None]; w=np.clip(dd/5,0,1); q=q*(1-w)+s*w; bc=BASE.get(n,next((v for k_,v in BASE.items() if n.startswith(k_)),(27,25,29)))
    if bc is not None: w=np.clip((dd-1)/3 if n.startswith('Gold') else (dd-3)/5,0,1); q=q*(1-w)+np.array(bc)*w      # far from any drawn pixel: plain part colour, never a smear
    c=Image.fromarray(q[y0:y1,x0:x1].round().astype('uint8')); c.resize((c.width*up,c.height*up),Image.LANCZOS).save(f'work/tex_{n}.png'); return [int(v) for v in(x0,x1,y0,y1)]
R=lambda x0,y0,x1,y1:(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
er=lambda m,k: nd.binary_erosion(m,iterations=k)
box={}
pl=nd.binary_dilation(nd.binary_closing(gold&(yy>250),iterations=2),iterations=2)
near_skin=nd.binary_dilation(skin,iterations=2)
for n,m in M.items():
    ok=er(m,3)
    if n in('Hair',): ok&=~near_skin&(mx<95)&(r-b<16)&(b-r<7)
    if n=='Torso': ok&=~nd.binary_dilation(poly((380,185),(440,192),(492,280),(478,275),(418,232)),iterations=2)&~nd.binary_dilation(poly((545,180),(650,200),(603,260),(590,296),(545,225)),iterations=3)&~near_skin
    if n[:3] in('Arm','Boo','Sho','Tor'): ok&=~pl
    if n[:3]=='Arm': ok&=mx<72                       # pale background at the sleeve's rim
    if n.startswith('Sho'): ok&=yy<1480
    if n=='HandR': ok&=~(gold&(yy<735))
    if n in('LegL','LegR'): ok&=~nd.binary_dilation(red,iterations=2)&(yy>(690 if n=='LegR' else 850))
    box[n]=tex(n,ok)
legs=er(M['LegL']|M['LegR'],3)&~nd.binary_dilation(red,iterations=2)&((xx>560)&(yy>725)|(yy>850)|poly((560,612),(600,625),(660,690),(672,730),(560,730),(520,800),(525,740),(548,640)))
box['LegLR']=tex('LegLR',legs,2)
# ---- coat: a back sheet that carries the lining, a front-left panel, a ribbon
F=poly((425,598),(400,603),(345,690),(284,800),(200,858),(100,915),(50,958),(-4,1046),(45,1024),(38,1000),(100,985),(84,1020),(320,868),(285,960),(245,1030),(170,1105),(148,1180),(112,1292),(165,1310),(220,1372),(212,1290),(212,1190),(222,1130),(280,985),(330,945),(455,830),(498,846),(516,760),(550,620))
dk=(mx<78)&(b>=r-3)&(abs(r-g)<14)&(g<=r+3); cm=(dk|nd.binary_closing(red,iterations=3))&(yy>598)
coat=cm&~M['HandL']&~M['HandR']&~M['ArmL']&~M['ArmR']&~M['BootL']&~M['BootR']&~M['ShoeL']&~M['ShoeR']
rib=red&poly((215,600),(292,600),(296,700),(275,730),(272,760),(284,806),(276,812),(215,740)); rib=nd.binary_fill_holes(nd.binary_closing(rib|(fig&poly((215,600),(292,600),(294,700),(275,730),(272,760),(284,806),(276,812),(215,740))),iterations=3))
coat&=~nd.binary_dilation(rib&(yy<800),iterations=2)&poly((418,598),(650,598),(716,850),(738,925),(768,985),(812,1030),(858,1068),(915,1125),(950,1160),(1010,1290),(850,1412),(740,1300),(560,1360),(300,1250),(225,1375),(100,1310),(20,1210),(-1,1100),(-1,1000),(60,900),(296,800),(352,700))
coat|=poly((425,582),(645,582),(648,603),(695,900),(690,1294),(598,1283),(560,1100),(415,1222),(300,1242),(290,1000),(298,806),(356,694),(412,606))
coat=nd.binary_opening(nd.binary_fill_holes(nd.binary_closing(coat,iterations=3)),iterations=2); l,k=nd.label(coat); coat=l==1+np.argmax(nd.sum(coat,l,range(1,k+1)))
F=nd.binary_opening(F&nd.binary_dilation(coat,iterations=1),iterations=1); l,k=nd.label(F); F=l==1+np.argmax(nd.sum(F,l,range(1,k+1)))
M.update(CoatBack=coat,CoatFront=F,Ribbon=rib)
hid=np.any([nd.binary_dilation(M[q],iterations=4) for q in('LegL','LegR','BootL','BootR','CoatFront','HandL','ArmL','ArmR','ShoeL','ShoeR')],0)
box['CoatBack']=tex('CoatBack',er(coat,4)&~hid&(yy>700)&(red|(mx<80))&~R(545,1182,588,1236),2)
hd=poly((384,734),(384,756),(344,778),(306,804),(296,804),(318,781),(348,756)); hz=nd.binary_dilation(M['HandL']|M['ArmL'],iterations=7)&F&~hd; keep=a.copy(); nb=F&nd.binary_dilation(hz|hd,iterations=9)&~hz&~hd&~M['HandL']&~M['ArmL']; a[hd]=np.median(a[nb&red],0); a[hz]=np.median(a[nb&(mx<60)],0)      # the red strap carries on where the hand used to cover it
box['CoatFront']=tex('CoatFront',(er(F,4)&~nd.binary_dilation(M['HandL']|M['ArmL'],iterations=7))|((hd|hz)&F),2); a[:]=keep; CR=poly((622,590),(645,590),(662,640),(690,745),(715,860),(750,948),(726,938),(700,880),(684,800),(664,705),(640,625)); CR=nd.binary_opening(CR&nd.binary_fill_holes(nd.binary_closing(red|dk,iterations=3))&~M['ArmR'],iterations=1); l,k=nd.label(CR); CR=l==1+np.argmax(nd.sum(CR,l,range(1,k+1))); M['CoatRight']=CR; box['CoatRight']=tex('CoatRight',er(CR,3)&~pl,2); box['Ribbon']=tex('Ribbon',er(rib,4)&red&~nd.binary_dilation(gold|M['ArmL'],iterations=4))
cl=poly((381,186),(425,178),(470,172),(560,180),(645,203),(601,258),(588,300),(560,240),(540,215),(470,205),(492,280),(478,275),(418,232)); box['Collar']=tex('Collar',er(cl&(red|(mx<70)),2))
# ---- relief trims, one mask per colour and base
g2=(r-b>26)&(r-g>5)&(r-g<62)&(g-b>7)&(r>62)&(g>r*.58); gold2=gold|(g2&nd.binary_dilation(gold,iterations=14)); gc=nd.binary_closing(gold2&~near_skin|gold2&(yy>250),iterations=2); gc=nd.binary_fill_holes(gc)
def trim(n,win,src=gc,mn=25,k=0):
    m=src&win; m=nd.binary_dilation(m,iterations=k) if k else m; l,q=nd.label(m,np.ones((3,3))); z=nd.sum(m,l,range(1,q+1)) if q else []; m=np.isin(l,1+np.where(np.array(z)>=mn)[0]); M[n]=m; box[n]=tex(n,m&(gold2|red|((mx>120)&(r-b>18)))&(~((r-b<.36*r)|(r<112))|(not n.startswith('GoldBr')))&(~((r-b<.36*r)&(r>95))|(not n.startswith('Gold'))) if m.sum() else np.ones_like(m)); return m
R=lambda x0,y0,x1,y1:(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)
br=poly((570,275),(665,300),(662,365),(634,382),(605,362),(568,315))
trim('GoldVest',R(415,268,500,536)&~poly((560,270),(670,270),(670,390),(560,390))|R(628,376,645,470)); trim('Brooch',br,gc|(br&(gold|(mx>95)|(red&R(620,320,650,350)))),40)
trim('GoldBelt',R(478,520,632,622)&~R(478,596,505,622)); trim('GoldShL',R(290,246,424,430)); trim('GoldShR',R(655,284,700,455))
trim('GoldBrL',R(262,520,372,712),mn=60); trim('GoldBrR',R(648,572,752,728),mn=40); trim('GoldBtL',R(280,1110,440,1412),mn=60); trim('GoldBtR',R(568,1130,710,1412),gc|poly((573,1142),(620,1153),(672,1186),(680,1192),(674,1202),(612,1168),(574,1157))|poly((612,1380),(646,1396),(646,1412),(612,1398)),mn=60); trim('GoldSoL',R(250,1412,364,1526),mn=60); trim('GoldSoR',R(606,1405,802,1514),mn=60)
rc=nd.binary_closing(red,iterations=2); trim('Sash',R(486,300,642,436),rc,400)
M['Strap']=poly((452,272),(480,276),(578,318),(603,338),(600,352),(560,336),(470,298),(440,286)); box['Strap']=tex('Strap',er(M['Strap'],2))
M['Belt1']=poly((432,540),(480,529),(522,523),(580,529),(645,546),(645,576),(585,560),(522,556),(480,559),(430,566)); box['Belt1']=tex('Belt1',er(M['Belt1']&M['Torso'],1))
M['Belt2']=poly((416,600),(422,578),(480,568),(540,560),(600,551),(646,556),(646,576),(600,572),(560,583),(500,597)); box['Belt2']=tex('Belt2',er(M['Belt2']&M['Torso'],1))
M['Belt3']=poly((512,590),(545,585),(610,632),(672,684),(672,722),(615,680),(560,632)); box['Belt3']=tex('Belt3',er(M['Belt3'],1))
np.savez_compressed('work/masks.npz',**{k:np.packbits(v) for k,v in M.items()}); 
for v,x0,cx in(('side',376,424.),('back',599,654.)):      # sides and back of the hair: the orange-outfit man's own drawn strands
    Image.open(f'{SKILL}/assets/heads/hair_{v}.png').save(f'work/tex_Hair_{v}.png'); box['Hair_'+v]=[x0-cx,x0+110-cx,35,145]
json.dump(box,open('work/box.json','w'))
import cv2
def outline(m,eps):
    c,_=cv2.findContours((cv2.resize((nd.gaussian_filter(m.astype(float),1.1)*255).astype('uint8'),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)>118).astype('uint8')*255,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); c=max(c,key=cv2.contourArea); return (cv2.approxPolyDP(c,eps*2,True)[:,0]/2.).tolist()
json.dump({n:outline(M[n],.6) for n in('CoatBack','CoatFront','Ribbon','CoatRight')},open('work/outlines.json','w'))
rng=np.random.RandomState(3); o=np.asarray(im).astype(float)*.35
for n,m in M.items(): c=rng.uniform(60,255,3); e=m&~er(m,2); o[m]+=c*.25; o[e]=c
Image.fromarray(o.clip(0,255).astype('uint8')).save('work/regions.png')
# ---- signed distances (px, 2x grid) for every relief mask
vest=poly((405,268),(425,285),(455,345),(488,392),(484,420),(470,470),(430,533),(380,533),(380,268))|poly((648,360),(638,440),(634,532),(690,532),(690,280),(640,280)); M['Vest']=vest
S2={}
for n in list(M):
    if n.startswith(('Gold','Brooch','Sash','Strap','Belt','Vest')) and M[n].any():
        ys,xs=np.where(M[n]); x0,x1,y0,y1=max(xs.min()-12,0),min(xs.max()+13,W),max(ys.min()-12,0),min(ys.max()+13,H); m=M[n][y0:y1,x0:x1].astype(float)
        m=np.asarray(Image.fromarray((nd.gaussian_filter(m,.8)*255).astype('uint8')).resize((m.shape[1]*2,m.shape[0]*2),Image.BICUBIC))>118
        S2[n]=(nd.gaussian_filter(nd.distance_transform_edt(~m)-nd.distance_transform_edt(m),1.6)/2).astype('float32'); S2[n+'_box']=np.array([x0,x1,y0,y1])
np.savez_compressed('work/sdf2d.npz',**S2)
allm=np.any([M[k] for k in('Hair','ArmL','ArmR','HandL','HandR','Torso','BootL','BootR','ShoeL','ShoeR','CoatBack','CoatFront','Ribbon')],0)|cl|poly((434,120),(470,60),(560,60),(582,125),(575,165),(545,215),(480,205),(440,160))
HL=(mx<95)&poly((400,0),(615,0),(615,130),(400,140)); HL=nd.binary_opening(HL); allm|=HL; allm&=~(poly((280,600),(292,600),(292,760),(276,812),(262,770),(276,700))&(b>r+12)); Image.fromarray((allm*255).astype('uint8')).save('work/figure.png')

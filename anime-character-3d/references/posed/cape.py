"""System Python, after prep.py. Back of the cape redrawn as flat vector shapes in the turnaround sheet's own pixels, then warped
row by row (left edge to left edge, right to right) onto the model's cape. Also the gold V and the emblem as relief masks."""
import os,json,numpy as np,cv2; from PIL import Image,ImageDraw; from scipy import ndimage as nd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
K,X,Y=6,600,95; W_,H_=310,530                       # supersampling, sheet offset, size
INK='#0b0a0c'; BLK='#131216'; MID='#1e1c21'; GRY='#29262c'; RED='#811b28'; HI='#97243250'[:7]; DEEP='#4b0b14'
im=Image.new('RGB',(W_*K,H_*K),MID); d=ImageDraw.Draw(im); q=lambda P:[((x-X)*K,(y-Y)*K) for x,y in P]
def shp(c,*P,ink=.9): d.polygon(q(P),fill=c); d.line(q(P+(P[0],)),fill=INK,width=max(1,int(ink*K)),joint='curve') if ink else None
# dark cloth
shp(GRY,(676,400),(690,335),(688,480),(702,496),(716,545),(724,574),(700,545),(668,520),(655,540),(662,480),ink=.6)
shp(BLK,(690,300),(700,300),(700,460),(730,486),(730,540),(724,574),(714,545),(702,496),(688,480),ink=0)
shp(GRY,(760,330),(780,330),(776,370),(768,435),(762,440),(758,400),ink=.6)
shp(BLK,(736,250),(765,292),(758,345),(758,420),(745,372),(738,320),ink=0)
shp(BLK,(796,205),(802,345),(812,400),(816,480),(812,570),(806,500),(800,400),(792,345),ink=0)
shp(GRY,(808,260),(822,320),(840,372),(870,455),(878,508),(855,484),(846,543),(828,558),(822,530),(816,480),(812,390),(806,330),ink=.7)
# red panels
shp(DEEP,(660,362),(668,340),(680,335),(672,385),(655,430),(632,478),(612,520),(612,480),(635,435),(648,400))
shp(RED,(678,362),(672,395),(655,480),(642,530),(634,560),(638,505),(650,455),(662,405))
shp(DEEP,(696,168),(701,190),(709,235),(718,285),(730,345),(700,345),(698,270),(696,230))
shp(RED,(706,232),(714,252),(724,285),(739,345),(752,395),(766,440),(781,490),(795,545),(800,578),(782,548),(755,518),(735,503),(730,485),(702,460),(700,400),(699,290))
shp(DEEP,(708,290),(717,330),(717,370),(729,420),(739,470),(739,503),(730,490),(723,440),(714,385),(711,345),ink=.4)
shp(RED,(749,280),(755,300),(757,345),(759,374),(753,362),(750,330)); shp(RED,(790,282),(793,345),(789,400),(783,450),(779,482),(768,450),(775,405),(783,345))
shp(RED,(804,180),(813,215),(827,270),(846,345),(866,395),(892,470),(905,540),(892,520),(876,466),(858,425),(838,375),(825,340),(812,290),(808,250))
shp(RED,(855,485),(878,512),(890,527),(878,522),(850,555),(809,594),(818,565),(822,532),(829,560),(846,545),(850,515))
# yoke, its folds, the red V
shp('#1b191e',(684,108),(816,108),(812,125),(800,150),(780,205),(761,263),(740,234),(709,170),(692,125),ink=0)
shp(GRY,(752,185),(790,150),(778,205),(761,255),ink=0); shp(BLK,(700,112),(722,150),(748,190),(748,235),(715,175),ink=0); shp(BLK,(722,112),(750,124),(778,112),(765,122),(750,130),(735,122),ink=0)
d.line(q([(750,108),(751,200),(753,245)]),fill=INK,width=int(1.2*K))
shp(RED,(684,108),(691,118),(700,148),(712,178),(735,226),(761,263),(765,292),(745,268),(722,240),(708,205),(698,170),(690,140)); shp(RED,(819,108),(812,130),(804,160),(796,195),(781,245),(765,292),(761,263),(775,225),(790,180),(800,145),(809,116))
for P in(((696,150),(712,195),(735,238),(760,275)),((806,130),(797,175),(780,230),(767,275))): d.line(q(P),fill='#97283a',width=int(1.*K),joint='curve')
v=Image.new('L',im.size); dv=ImageDraw.Draw(v)
for P in(((692,122),(699,146),(710,171),(723,200),(741,234),(761,263)),((809,120),(801,146),(791,172),(779,206),(761,263))): dv.line(q(P),fill=255,width=int(2.7*K),joint='curve')
# ---- warp to the model (x mirrored: this is seen from behind)
XL=[(238,420),(258,362),(300,374),(360,384),(440,392),(520,402),(575,405),(603,404),(700,345),(800,285),(860,200),(960,60),(1045,-2),(1400,-30)]
XR=[(238,600),(262,630),(284,650),(360,645),(440,640),(520,644),(575,645),(603,650),(700,674),(850,702),(950,745),(1050,845),(1150,952),(1270,1004),(1400,1014)]
STAND=os.environ.get('POSE','drawn')=='stand'
if STAND: import pose; XL,XR=pose.CXL,pose.CXR
SL=[(108,690),(116,689),(145,694),(170,696),(262,697),(280,686),(310,676),(345,667),(385,655),(425,640),(455,630),(480,622),(510,618),(610,616)]; SR=[(108,813),(116,813),(150,808),(180,806),(220,808),(262,812),(290,822),(325,835),(350,842),(395,856),(440,872),(480,885),(520,892),(610,896)]
RM=[(236,108),(262,118),(600,277),(1400,598)]; f=lambda t,T:np.interp(t,*zip(*T)); box=[-34,1024,232,1410]; U=2
r,c=np.mgrid[box[2]:box[3]:1/U,box[0]:box[1]:1/U]; rs=f(r,RM); a,b=f(r,XL),f(r,XR); u=(b-c)/(b-a); sl,sr=f(rs,SL),f(rs,SR); mx=((sl+u*(sr-sl)-X)*K).astype('float32'); my=((rs-Y)*K).astype('float32')
g=lambda i:cv2.remap(cv2.GaussianBlur(np.asarray(i),(0,0),K/4),mx,my,cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
B=json.load(open('work/box.json')); Image.fromarray(g(im)).save('work/tex_Cape.png'); B['Cape']=box
ln=Image.new('RGB',(W_*K,H_*K),'#4f0e17'); d=ImageDraw.Draw(ln)                        # lining of the hanging cape: long vertical folds
for x,w,c in((630,9,'#36080f'),(650,12,'#6d1722'),(676,8,'#36080f'),(700,14,'#651520'),(722,9,'#36080f'),(748,13,'#6d1722'),(772,8,'#36080f'),(796,14,'#651520'),(822,9,'#36080f'),(846,12,'#6d1722'),(872,9,'#36080f')): t=756+(x-756)*.5; d.polygon(q([(t,150),(t+w*.25,150),(x+w,620),(x-w*.2,620)]),fill=c)
Image.fromarray(g(ln)).save('work/tex_Lining.png'); B['Lining']=box
S=dict(np.load('work/sdf2d.npz'))
def sd(n,m,bx): # m on a 2x grid
    S[n]=(nd.gaussian_filter(nd.distance_transform_edt(~m)-nd.distance_transform_edt(m),1.2)/2).astype('float32'); S[n+'_box']=np.array(bx)
V=g(v)>127; sd('CapeV',V[:(620-232)*2,(320+34)*2:(700+34)*2],[320,700,232,620])
# ---- emblem from the big detail panel, 1.32x, centred on the cape
e=np.asarray(Image.open('sheet2.png').convert('RGB'))[42:172,1148:1278].astype('uint8'); Z=1.32; n=int(130*Z*2); E=cv2.resize(e,(n,n),interpolation=cv2.INTER_CUBIC)[:,::-1]; t=E.astype(int); m=(t[...,0]-t[...,2]>34)&(t[...,0]>78)
m=nd.binary_fill_holes(nd.binary_opening(nd.binary_closing(m,iterations=2),iterations=1)); l,k=nd.label(m); z=nd.sum(m,l,range(1,k+1)); m=np.isin(l,1+np.where(z>250)[0])
i=nd.distance_transform_edt(~nd.binary_erosion(m,iterations=2),return_distances=False,return_indices=True); w=n//2; x0,y0=522-w//2,258; Image.fromarray(E[tuple(i)]).save('work/tex_Emblem.png'); B['Emblem']=[x0,x0+n/2,y0,y0+n/2]; sd('Emblem',m,[x0,x0+n/2,y0,y0+n/2])
json.dump(B,open('work/box.json','w')); np.savez_compressed('work/sdf2d.npz',**S)
# ---- the cape now starts at the shoulders
z=np.load('work/masks.npz'); m=np.unpackbits(z['CoatBack'])[:1536*1024].reshape(1536,1024); p=Image.fromarray(m*255); ImageDraw.Draw(p).polygon([(362,258),(395,244),(430,238),(590,238),(630,262),(650,284),(645,360),(640,440),(644,520),(645,575),(650,606),(600,640),(440,640),(404,606),(405,575),(402,520),(392,440),(384,360),(374,300)],fill=255)
h=(cv2.resize((nd.gaussian_filter((np.asarray(p)>0).astype(float),1.1)*255).astype('uint8'),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)>118).astype('uint8')*255; cn=max(cv2.findContours(h,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
O=json.load(open('work/outlines.json')); O['CoatBack']=(cv2.approxPolyDP(cn,1.2,True)[:,0]/2.).tolist(); json.dump(O,open('work/outlines.json','w'))
# ---- trousers: the coat's red fringe does not belong on them
a=np.asarray(Image.open('work/tex_LegLR.png').convert('RGB')).copy(); t=a.astype(int); m=nd.binary_dilation(nd.gaussian_filter((t[...,0]-t[...,2]).astype(float),1.5)>9,iterations=6); a[m]=0
Image.fromarray(cv2.inpaint(a,m.astype('uint8'),5,cv2.INPAINT_TELEA)).save('work/tex_LegLR.png')
if STAND: # hanging front panels: drawn folds, the picture's own lapel near the belt
    x0,x1,y0,y1=bx=[300,740,580,1170]; k=8; im=Image.new('RGB',((x1-x0)*k//2*1,(y1-y0)*k//2),'#1e1c21'); d=ImageDraw.Draw(im); q=lambda P:[((x-x0)*k/2,(y-y0)*k/2) for x,y in P]
    for c,P in(('#131216',[(470,640),(486,640),(462,860),(452,1000),(446,1110),(428,1110),(436,960),(448,820)]),('#29262c',[(505,650),(524,650),(500,800),(478,950),(462,1120),(452,1120),(462,950),(482,800)]),('#131216',[(425,700),(436,700),(408,880),(396,1090),(380,1090),(390,880)]),('#29262c',[(400,760),(412,760),(384,930),(372,1050),(360,1050),(372,900)]),
               ('#811b28',[(468,680),(478,694),(452,738),(415,778),(372,812),(376,784),(410,756),(442,722)]),('#131216',[(646,640),(654,640),(672,860),(684,1040),(676,1040),(660,860)]),('#29262c',[(636,680),(643,680),(660,900),(668,1030),(662,1010),(648,860)])): d.polygon(q(P),fill=c)
    d.line(q([(478,694),(452,738),(415,778),(372,812)]),fill='#0b0a0c',width=5)
    tr=Image.new('L',im.size); dt=ImageDraw.Draw(tr); [dt.line(q(P+P[:1]),fill=255,width=int(2*w*k/2),joint='curve') for P,w in((pose.PANEL,8),(pose.SIDE,6))]; tr=np.asarray(tr)>0          # trim painted, not taken from the mesh: crisp
    im=np.asarray(im).copy(); im[nd.binary_dilation(tr,iterations=4)]=(11,10,12); im[tr]=(129,27,40); V_=cv2.resize(cv2.GaussianBlur(np.asarray(im),(0,0),1.5),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA).astype(float)
    r,c=np.mgrid[y0:y1:.5,x0:x1:.5]; b=B['CoatFront']; o=cv2.remap(np.asarray(Image.open('work/tex_CoatFront.png').convert('RGB')),((pose.src(c,r)-b[0])*2).astype('float32'),((r-b[2])*2).astype('float32'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(float)
    tk=cv2.resize(tr.astype('uint8'),(r.shape[1],r.shape[0]),interpolation=cv2.INTER_AREA)>0; w=(np.clip((700-r)/45,0,1)*(c<560)*~(tk&(r>606)))[...,None]; Image.fromarray((o*w+V_*(1-w)).astype('uint8')).save('work/tex_Panels.png'); B['Panels']=bx; json.dump(B,open('work/box.json','w'))

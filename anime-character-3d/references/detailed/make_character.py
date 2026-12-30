"""A complete, detailed character.json written by a script: spiky white hair (67 locks), zip jacket with a slanted collar, hands in
pockets, uneven stance, turned shoes with redrawn line art. All numbers are pixels of a sheet that is not included, so copy the
structure and the lock() helper, not the values. It writes character.json beside itself; run draw_shoe.py into ./shoe first."""
import json, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
D=['#302e3b','#2d2b37','#2b2933','#27252f','#16151d','#0c0c13']; SK=['#f3cdbb','#e0ab95','#c98d78']; HA=['#e7dfec','#d3c9dc','#a79bb2','#8f8399','#ffffff']; WH=['#e6e5ea','#c9c7d2','#a5a1b0','#ffffff','#87839a']
EX=['neutral','smirk','angry','surprised','sad','calm']; WIN=[146,74,210,144]
def T(*r): return [list(x) for x in r]
SP=[0,9,-8,4,-12,12,-4]; locks=[]
def lock(view,start,tip,w,bulge=0,push=2,peak=.42,flick=0,**k):
    (a,b),(c,d)=start,tip; dx,dy=c-a,d-b; L=(dx*dx+dy*dy)**.5; nx,ny=(dy/L,-dx/L)
    if ny>0: nx,ny=-nx,-ny                                                    # bulge>0 lifts the middle upward
    p=[[a+dx*t+nx*L*h,b+dy*t+ny*L*h] for t,h in((0,0),(.36,bulge*.9),(.74,bulge*.55-flick),(1,0))]
    locks.append(dict(view=view,pts=[[round(v,1) for v in q] for q in p],width=w,push=push,peak=peak,**k))
F=(177,58);S=(419,55);B=(624,61)
# front: outline spikes, flicked up at the tip
for t,w,b,o in(((145,47),12,-.16,[-4]),((155,43),10,-.14,[5]),((166,43),8,-.05,[-3]),((181,41),9,.05,[2]),((199,43),13,-.16,[-5]),((210,49),13,-.14,[4]),((219,63),15,.12,[-7,9]),((226,72),16,.14,[0]),((225,81),16,.2,[-9,8]),((228,90),16,.24,[1]),((223,98),15,.28,[-6,9]),((216,106),13,.3,[0]),
 ((132,61),15,.12,[-6,8]),((126,70),16,.14,[0]),((123,80),16,.2,[-8,8]),((126,94),16,.25,[1]),((131,101),15,.28,[-7,8]),((138,107),13,.3,[0])): lock('front',(F[0]+(t[0]-F[0])*.3,68),t,w*(.72 if t[1]<52 else 1),max(b,.12),2,.38,.13 if t[1]<96 else .04,offset=[v+SP[len(locks)%len(SP)] for v in o],thick=.42,root=-7,sharp=1.1)
# fringe
for t,w,b,p in(((152,109),12,.28,3),((147,101),12,.3,2.4),((158,99),8,.22,3.4),((165,95),7,.14,3.2),((172,109),13,.05,4.6),((179,106),12,-.02,5),((184,97),7,.1,3.6),((192,93),7,.18,3.2),((199,101),12,.24,3.4),((205,107),12,.28,2.8),((210,101),11,.3,2.2),((143,104),10,.32,2)): lock('front',(F[0]+(t[0]-F[0])*.12,F[1]+4),t,w,b,p,.5,root=-4)
# side: midline outline spikes, then the locks lying over the temple
for t,w,b in(((401,48),9,-.08),((415,44),6,0),((419,42),6,0),((434,44),10,-.14),((456,49),13,-.1),((465,58),14,.1),((473,72),15,.16),((476,86),15,.22),((472,98),14,.26),((462,107),12,.28),((387,53),12,-.08),((376,67),14,.12),((378,78),13,.18),((371,84),15,.2),((376,98),15,.24),((385,107),13,.28)): lock('side',(S[0]+(t[0]-S[0])*.3,68),t,w*(.72 if t[1]<52 else 1),max(b,.12),2,.38,.13 if t[1]<96 else .04,single=True,offset=[SP[(len(locks)*3)%len(SP)]*.8],thick=.42,root=-7,sharp=1.1)
for t,w,b,p in(((430,110),13,.06,3),((424,106),12,.02,2.4),((437,103),12,.12,3),((445,98),12,.16,3),((453,110),12,.2,2.6),((414,93),12,-.02,2.2),((404,95),13,.08,2.4),((396,101),13,.14,2.6),((389,96),13,.18,2.4),((409,90),12,.03,3.2)): lock('side',(S[0]+(t[0]-S[0])*.15,S[1]+6),t,w,b,p,.5,root=-4)
# back
for t,w,b,p in(((622,111),15,.02,4),((611,107),13,.08,3.4),((636,106),13,.08,3.4),((601,102),13,.16,3),((648,104),13,.18,3),((592,101),13,.2,2.6),((656,102),13,.22,2.6),((616,99),13,.04,4.4),((630,98),13,.04,4.4),((606,92),13,.12,3.8),((642,93),13,.14,3.8)): lock('back',(B[0]+(t[0]-B[0])*.12,B[1]+3),t,w,b,p,.5,root=-4)
def shoe(n):
    c,f=(90,1) if n=='L' else (285,-1)
    up=((757,9,418,390),(762,11,421,376),(768,13,427,364),(774,15.5,433,359),(780,17,440,357),(785,18.5,450,356.5),(788,19,458,356.5),(792,19.5,465,356.5),(801,20,469,356)); so=((799,22,470,354.5),(805,22.5,470,354),(811.5,21,466,355))
    q=lambda R:[[r,c-w,c+w,a,b] for r,w,a,b in R]
    return {"name":"Shoe"+n,"colors":WH,"edge":1.4,"pure":38,"lines":["#6b6676","#544f5e","#37343f"],"drawn":{"side":{"file":"shoe/shoe_side.png","cols":[352,476],"rows":[750,816]},"front":{"file":"shoe/shoe_front.png","cols":[-24,24],"rows":[750,816]},"back":{"file":"shoe/shoe_back.png","cols":[-24,24],"rows":[750,816]}},"turn":21,"tris":18000,"rows":[754,813],"ink":.5,"boxes":{"front":[54,754,128,813] if n=='L' else [248,754,320,813],"side":[354,754,471,813],"back":[676,754,739,813] if n=='L' else [516,754,580,813]},
     "shapes":[{"type":"loft","yaw":21*f,"p":2.5,"sm":2,"rows":q(up)},{"type":"loft","yaw":21*f,"blend":.6,"p":2.7,"sm":.6,"rows":q(so)}]}
C={"sheet":"sheet.png","height_m":1.8,"thr":24,"edge_px":2.2,
"views":{"front":{"box":[46,41,325,814],"head":42,"foot":812,"cx":178},"side":{"box":[344,41,488,814],"head":42,"foot":812,"cx":415},"back":{"box":[516,41,739,814],"head":42,"foot":812,"cx":624}},
"face_paint":{"window":WIN,"cx":177.5,"skin":"#f3cdbb","shade":"#dba08a","ink":"#1b1720","iris":"#8ea2bd","brow":"#2c2733","lip":"#dfae9b","lash":.95,"eye":{"dx":14.2,"row":102.8,"w":14.6,"h":5.3,"tilt":1.0},"brow_row":98,"brow_w":15.5,"brow_thick":1.3,"brow_tilt":2.1,"nose_row":119,"mouth_row":126.3,"mouth_w":12,"mouth_curve":.5,"expressions":EX},
"parts":[
{"name":"Head","colors":SK,"rows":[78,140],"boxes":{"front":[153,78,203,140],"side":[421,86,463,140]},"shapes":[{"type":"ball","center":[178,421,86],"radii":[25,31,29]},{"type":"loft","p":2.1,"sm":3,"blend":8,"rows":T([86,153,203,452,394],[100,152.5,203.5,453.5,394],[110,153.5,202.5,454,397],[118,155.5,200.5,454,404],[124,159,196.5,453,414],[130,165,191,451,424],[135,171,185,449,431],[139.5,175.5,180.5,447,438])}],
 "nose":{"row":117.6,"depth":6.5,"width":3.2,"height":17},"face":{"window":WIN,"images":{e:f"faces/face_{e}.png" for e in EX}},"ink":.5},
{"name":"Ears","flat":True,"colors":["#efc5b1"]+SK,"ramp":[[120,"#cf957f"],[165,"#e0ab95"],[205,"#f3cdbb"]],"rows":[90,119],"sym":True,"ink":.35,"boxes":{"front":[141,90,155,119],"side":[408,90,422,117],"back":[590,98,606,121]},"shapes":[{"type":"ball","mirror":True,"yaw":-22,"center":[150,416,102],"radii":[4,6.5,11]},{"type":"ball","mirror":True,"blend":2,"center":[152,418,111],"radii":[3,4,5]},{"type":"ball","mirror":True,"op":"cut","blend":1.5,"center":[145,414.5,101],"radii":[3,3.6,6.5]}]},
{"name":"Neck","flat":True,"colors":["#e6b6a1"]+SK,"rows":[118,142],"boxes":{"front":[159,126,197,140],"side":[402,112,436,137],"back":[602,118,646,127]},"shapes":[{"type":"limb","points":[[178,416,112,15],[178,414,140,17.5],[178,412,160,20]]}]},
{"name":"Jacket","voxel":0.85,"colors":D,"edge":3,"pure":45,"rows":[122,381],"boxes":{"side":[352,122,474,372]},"ink":.62,"relax":7,"tris":45000,"shapes":[
  {"type":"loft","p":2.35,"sm":5,"rows":T([155,134,222,440,377],[163,115,241,439,371],[172,97,259,439,368],[182,92,264,440,366],[200,98,258,446,366],[230,111,244,452,368],[262,116.5,240,455,371],[300,121,236,459,376],[320,118,237.5,466,379],[340,117,242,470,381],[358,114,246,471,380],[371,113,247,467,379],[379,113,247,466,380]),"hollow":{"wall":4,"open":"bottom","depth":10}},
  {"type":"loft","p":2.15,"sm":3,"blend":4,"rows":T([118,138,218,441,383],[134,136,220,445,380],[146,139,217,449,377],[152,134,222,447,374],[159,131,225,443,373]),"hollow":{"wall":3,"open":"top","depth":26}},
  {"type":"plane","op":"cut","blend":1.5,"center":[178,415,133.5],"tilt":15.5},
  {"type":"limb","mirror":True,"blend":6,"joint":3,"points":[[103,394,187,19],[97,389,228,21],[92,383,262,23],[89,383,284,23.5],[89,392,306,22.5],[91,401,324,20.5]]},
  {"type":"limb","mirror":True,"blend":3,"points":[[92,404,326,17.5],[96,415,341,15]]},
  {"type":"limb","mirror":True,"op":"cut","blend":1.5,"points":[[97,418,345,11.5],[102,428,363,16]]}]},
{"name":"Zipper","colors":["#cfccd8","#8f8c9b"],"rows":[142,381],"boxes":{"front":[174,142,183,381],"side":[434,142,452,184],"back":[516,142,517,143]},"flat":True,"ink":.35,"shapes":[{"type":"limb","joint":.5,"points":[[178,448.5,146,1.3],[178,448,152,1.3],[178,443.5,160,1.3],[178,440.5,172,1.3],[178,442,184,1.3],[178,447,202,1.3],[178,452.5,230,1.3],[178,455.5,262,1.3],[178,459.5,299,1.3],[178,466,320,1.3],[178,470.3,340,1.3],[178,471.2,357,1.3],[178,467.5,371,1.3],[178,466,379,1.3]]},{"type":"limb","blend":.5,"points":[[178,449.3,146,1.5],[178,449,155,2]]}]},
{"name":"Hands","colors":SK,"pure":45,"rows":[334,392],"boxes":{"front":[80,334,124,392],"side":[408,336,444,381],"back":[540,340,572,390]},"sym":True,"ink":.55,"shapes":[{"type":"limb","mirror":True,"joint":3,"points":[[95,413,332,11.5],[98,422,349,12.3],[104,428,361,12],[108,428,371,10.5],[110,424,384,7]]}]},
{"name":"Pants","colors":D,"fit":["back"],"edge":2.6,"pure":45,"rows":[370,782],"ink":.62,"relax":7,"tris":45000,"shapes":[{"type":"loft","p":2.3,"sm":5,"rows":T([364,119,239,463,383],[380,109,249,464,382],[392,105,255,464,384],[410,102.5,257.5,463,387],[424,104,256.5,460,389])},{"type":"loft","blend":1.5,"auto":[416,776],"which":"left","smooth":1.6,"sm":2,"p":2.25,"hollow":{"wall":4,"open":"bottom","depth":10}},{"type":"loft","blend":1.5,"auto":[416,776],"which":"right","smooth":1.6,"sm":2,"p":2.25,"hollow":{"wall":4,"open":"bottom","depth":10}}]},
*[shoe(n) for n in "LR"],
{"name":"Hair","colors":HA,"edge":1.3,"pure":42,"lines":["#6f6478","#8a7f92"],"ramp":[[95,"#7d718c"],[135,"#978aa6"],[165,"#ab9fb8"],[200,"#d3cade"],[222,"#e4ddea"],[245,"#f4f0f7"]],"source":{"front":{"box":[762,48,935,172],"x":[[765,125],[932,228]],"row":[[50,41],[166,109]]}},"rows":[40,128],"ink":.32,"tris":80000,"cap":{"center":[177.5,424,87],"radii":[35,40,32],"drop":-9},
 "shapes":[{"type":"loft","p":2.1,"sm":3,"rows":T([72,147,209,444,387],[86,149,207,428,385.5],[95,150.5,205.5,413,386],[107,153,203,411,389.5],[117,157,199,410,394],[126,160,196,408,398])}],"locks":locks}
]}
json.dump(C,open('character.json','w'),indent=1); print(len(locks),'locks')

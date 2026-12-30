"""Blender. The orange-outfit man's own head, face, ears and neck, with new hair traced from this picture."""
import sys,os; C=os.path.dirname(os.path.abspath(__file__)); SKILL=os.environ.get('SKILL',os.path.expanduser('~/.claude/skills/anime-character-3d')); os.environ.setdefault('REF_PNG',C+'/sheet.png'); sys.path.insert(0,SKILL+'/references/example'); T=C+'/work/tex_face'; os.makedirs(T,exist_ok=True)
import bpy,numpy as np; bpy.ops.wm.read_factory_settings(use_empty=True)
import build_geo as B, hair, paint; paint.TEX=T
CX,CH,K=517.,216.,1.90                                    # face centre column, chin row, scale to this picture
f=lambda P:[(((c-CX)/K/.678+75.75)*10,((((r-CH)/K))/.678+162)*10) for c,r in P]
w=lambda px:px/K/.0678
FR=[([(520,62),(492,78),(474,100),(462,148)],24,1.6,5),([(520,55),(500,70),(482,90),(468,124)],26,2.4,1),([(522,55),(507,75),(494,95),(477,117)],26,3.0,2),
 ([(530,50),(512,75),(503,98),(496,126)],24,3.2,0),([(532,50),(522,78),(512,105),(519,140)],24,3.8,3),([(536,48),(530,72),(526,95),(524,120)],15,3.2,5),([(526,60),(516,85),(512,105),(507,122)],16,2.8,6),
 ([(538,48),(545,62),(551,85),(558,119)],20,3.4,1),([(542,48),(556,70),(565,95),(571,126)],24,3.0,2),([(546,50),(566,74),(576,100),(565,142)],24,2.2,5),([(515,58),(482,80),(462,105),(452,124)],26,1.4,6),([(500,60),(468,80),(452,105),(459,136)],24,.9,4),
 ([(550,52),(574,76),(582,100),(580,130)],22,1.2,6),([(536,44),(533,56),(533,68),(530,86)],14,3.4,5),([(541,44),(546,54),(549,66),(553,86)],14,3.4,5)]
hair.FR=[(f(P),w(a),p,v) for P,a,p,v in FR]
SIL=[([(530,40),(515,20),(502,11),(481,3)],13,2,13,2.01),([(528,42),(495,24),(468,19),(443,24)],26,1.6,5,4),([(520,46),(470,34),(445,42),(417,55)],30,1.5,-5,5),([(500,52),(455,56),(430,74),(411,90)],28,1.2,-6,4),
 ([(480,70),(445,84),(432,102),(421,120)],24,1,-7,6),([(470,84),(442,104),(434,118),(425,131)],20,.8,-4,7),([(526,42),(480,22),(450,30),(430,44)],26,1,10,5),([(500,50),(450,50),(428,68),(418,82)],26,1,11,6),([(480,70),(440,90),(428,108),(424,122)],24,.8,12,7),
 ([(536,40),(546,20),(553,14),(565,13)],9,1.8,17,3.01),([(536,42),(560,24),(574,30),(588,38)],24,1.5,-9,4),([(545,46),(578,40),(592,58),(606,71)],28,1.4,-6,5),([(555,56),(585,64),(594,80),(605,95)],26,1.2,-6,4),([(565,70),(588,86),(592,100),(599,114)],22,1,-7,6),([(570,86),(586,104),(586,118),(589,132)],18,.8,-4,7),
 ([(536,42),(566,30),(584,42),(598,56)],26,1,10,5),([(555,54),(588,70),(596,88),(600,104)],26,1,12,6),([(480,40),(478,20),(510,8),(500,5)],2,1,0,2)][:-1]
_lock=hair.lock
def lock(V,F,UV,P,wid,var,*a,**b):           # .01 marks a crown spike: round and tapered, swept back, so it is a spike from the side too and not a knob
    if abs(var%1-.01)<1e-6: b.update(thick=.75,root=.95,peak=.22)
    _lock(V,F,UV,P,wid,var,*a,**b)
hair.lock=lock
hair.SIL=[(f(P),w(a),p,o,v) for P,a,p,o,v in SIL]
paint.masks=lambda:None
for e in('neutral','angry','focused','surprised','smirk','calm'): paint.face(e)
paint.neck(); B.build_head(); B.build_neck(); B.build_ear(1); B.build_ear(-1); hair.build_hair(); B.build_arm(1,.5); B.build_arm(-1,.5)
D=bpy.data.objects
np.savez(C+'/work/headinfo.npz',S=B.S,Z0=B.Z0,face=np.array(paint.FACE))
# single springy strand on the crown
import build_geo as g; V,F,UV=[],[],[]
P=[(535,24,0),(531,14,-1),(526,5,-1),(520,-3,0)]; hair.lock(V,F,UV,[np.array([(c-CX)/K,hair.YC+d,B.Z0-145.75-(r-CH)/K]) for c,r,d in P],1.9,7,.7); B.poly_mesh('Strand',V,F)
bpy.ops.wm.save_as_mainfile(filepath=C+'/work/head.blend')

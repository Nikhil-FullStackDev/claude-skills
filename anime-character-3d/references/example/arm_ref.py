"""System Python. Warp the drawn arm/fist shading of the arm sheet onto the model's own arm outline.
python arm_ref.py ARM_SHEET -> model/ref_arm_{front,side,back}.png (R=shade, G=line, B=valid) on the paint.py mask grid."""
import sys,os,re,numpy as np
from PIL import Image
from scipy import ndimage as nd
HERE=os.path.dirname(os.path.abspath(__file__)); UP=5; ROWS=(140,812); VIEWS=dict(front=(50,335),side=(360,500),back=(535,775)); K=4
src=open(HERE+'/build_geo.py').read(); AR=np.array(eval(re.search(r'AR=np.array\((\[\[.*?\]\]),float',src,re.S).group(1)),float)
A=Image.open(sys.argv[1]).convert('RGB')
def crop(b,flip=False):
    c=A.crop(b); c=c.transpose(Image.FLIP_LEFT_RIGHT) if flip else c; a=np.asarray(c.resize((c.width*K,c.height*K),3),float); r,g,bl=a[...,0],a[...,1],a[...,2]
    skin=(g>r*.56)&(bl>r*.36)&(r>95)&(r-bl>35); skin=nd.binary_opening(skin,iterations=2); l,n=nd.label(nd.binary_closing(skin,iterations=5)); sz=nd.sum(skin,l,range(1,n+1)); m=nd.binary_fill_holes(l==1+np.argmax(sz))
    inn=nd.binary_erosion(m,iterations=6); sh=(224-r)/50; ln=(142-r)/62
    i=nd.distance_transform_edt(~inn,return_distances=False,return_indices=True); ln=np.where(inn,ln,0)
    gap=inn&(a.max(2)<95)&(r-bl<30); gap=nd.binary_dilation(gap,iterations=5); ln=np.where(gap,.38,np.minimum(ln,.75))      # see-through gaps become soft dark, not black
    return np.clip(sh,0,1.1)[tuple(i)]*np.where(inn,1,.9),np.clip(ln,0,1.2),m
def at(im,x,y): return nd.map_coordinates(im,[y,x],order=1,mode='nearest')
def arm(P,ys,rs,lo,hi):                       # panel rows ys <-> sheet rows rs; lo/hi = model edges per sheet row
    sh,ln,m=P; H=m.shape[0]; e=np.array([(np.where(q)[0][[0,-1]] if q.any() else (0,1)) for q in m],float); e=nd.gaussian_filter1d(nd.median_filter(e,(9,1)),5,axis=0)
    def f(X,R): y=np.interp(R,rs,ys); u=np.clip((X-lo(R))/(hi(R)-lo(R)),.02,.98); a,b=at(e[:,:1],0*y,y),at(e[:,1:],0*y,y); x=a+u*(b-a); return at(sh,x,y),at(ln,x,y)
    return f
def hand(P,sb,db):                            # box to box
    def f(X,R): x=sb[0]+(X-db[0])/(db[2]-db[0])*(sb[2]-sb[0]); y=sb[1]+(R-db[1])/(db[3]-db[1])*(sb[3]-sb[1]); return at(P[0],x,y),at(P[1],x,y)
    return f
col=lambda i,o=0:(lambda R:np.interp(R,AR[:,0],AR[:,i])+o)
def bbox(P,y0): y,x=np.where(P[2][y0:]); return (np.percentile(x,.3),y0,np.percentile(x,99.7),y0+y.max())
fr=crop((333,180,440,590),True); si=crop((490,190,592,590)); bk=crop((620,180,712,590)); fi=crop((415,690,485,785))
Y=lambda v,top:(np.array(v)/4+160-top)*K       # ref_arm.png rows -> this crop
V=dict(front=(arm(fr,Y([130,540,1290],180),[255,299,404],col(1),col(2)),hand(fi,bbox(fi,16*K),(73,407,104,454))),
 side=(arm(si,Y([190,520,1230],190),[256,303,406],col(3),col(4)),hand(si,bbox(si,int(Y([1240],190)[0])),(421,408,452.5,453.5))),
 back=(arm(bk,Y([130,560,1290],180),[255,300,404],col(1,463.5),col(2,463.5)),hand(bk,bbox(bk,int(Y([1300],180)[0])),(537,406,568,454))))
for v,(fa,fh) in V.items():
    x0,x1=VIEWS[v]; X,R=np.meshgrid((np.arange((x1-x0)*UP)+.5)/UP+x0,(np.arange((ROWS[1]-ROWS[0])*UP)+.5)/UP+ROWS[0])
    w=np.clip((R-402)/7,0,1); a,h=fa(X,R),fh(X,R); o=[p*(1-w)+q*w for p,q in zip(a,h)]
    if v!='side':
        c={'front':190.5,'back':654}[v]; Xm=np.where(X>c,2*c-X,X); a,h=fa(Xm,R),fh(Xm,R); o=[p*(1-w)+q*w for p,q in zip(a,h)]
    ok=(R>225)&(R<470); Image.fromarray((np.clip(np.stack([o[0],o[1],ok],-1),0,1)*255).astype('uint8')).save(f'{HERE}/ref_arm_{v}.png')

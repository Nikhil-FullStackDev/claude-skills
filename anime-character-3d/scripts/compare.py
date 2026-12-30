"""Measure a render against one view of the sheet. System Python: numpy, pillow, scipy.
python compare.py SHEET.png x0,y0,x1,y1 RENDER.png OUT.png [--thr 24]
Prints silhouette IoU and the worst rows; OUT = sheet | render | overlay (red: only sheet, blue: only render)."""
import argparse, numpy as np
from PIL import Image
from scipy import ndimage as nd
from figmask import figure
p=argparse.ArgumentParser(); p.add_argument('sheet'); p.add_argument('box'); p.add_argument('render'); p.add_argument('out'); p.add_argument('--thr',type=float,default=24)
a=p.parse_args(); box=tuple(map(int,a.box.split(',')))
def clean(m):
    m=nd.binary_opening(m,iterations=1); l,n=nd.label(m)
    if n==0: raise SystemExit('no figure found: change --thr or the box')
    z=nd.sum(m,l,range(1,n+1)); m=np.isin(l,1+np.where(z>z.max()*.03)[0])
    h,k=nd.label(~m); q=nd.sum(~m,h,range(1,k+1)); return m|np.isin(h,1+np.where(q<m.sum()*.004)[0])   # fill pinholes, keep the gaps between limbs
sh=np.asarray(Image.open(a.sheet).convert('RGB').crop(box),float)
bg=np.median(np.concatenate([sh[:,:4].reshape(-1,3),sh[:,-4:].reshape(-1,3)]),0); k=sh@bg/(bg@bg)
shadow=(k<1)&(k>.65)&(np.linalg.norm(sh-k[...,None]*bg,axis=2)<9)      # floor shadow = darker background of the same hue
if bg.mean()>150: shadow[:]=False                               # on a pale page grey clothes look like shadow; crop floor shadows out instead
shadow[:int(len(sh)*.92)]=False                                 # only near the feet, or dark hair would go too
M=clean(figure(sh,a.thr)&~shadow)
rn=Image.open(a.render).convert('RGBA'); R=np.asarray(rn)[...,3]>127
if R.all(): raise SystemExit('render needs a transparent background (use render_views.py)')
def bb(m): y,x=np.where(m); return x.min(),y.min(),x.max()+1,y.max()+1
b0,b1=bb(M),bb(R); H=900; k0,k1=H/(b0[3]-b0[1]),H/(b1[3]-b1[1])
def norm(im,b,k,mode): w=max(1,round((b[2]-b[0])*k)); return im.crop(tuple(map(int,b))).resize((w,H),mode)
m0=np.asarray(norm(Image.fromarray(M),b0,k0,0)); m1=np.asarray(norm(Image.fromarray(R),b1,k1,0)); W=max(m0.shape[1],m1.shape[1])+60
def put(m,dx): o=np.zeros((H,W)+m.shape[2:],m.dtype); x=(W-m.shape[1])//2+dx; o[:,x:x+m.shape[1]]=m; return o
P=put(m0,0); iou=lambda A,B:(A&B).sum()/(A|B).sum(); dx=max(range(-28,29),key=lambda d:iou(P,put(m1,d))); Q=put(m1,dx)
print(f'silhouette IoU {iou(P,Q):.3f}  aspect sheet {m0.shape[1]/H:.3f} render {m1.shape[1]/H:.3f}')
band=30; e=[((P[y:y+band]^Q[y:y+band]).sum()/max(P[y:y+band].sum(),1),y) for y in range(0,H,band)]
for v,y in sorted(e,reverse=True)[:5]: print(f'  sheet rows {b0[1]+box[1]+y/k0:.0f}-{b0[1]+box[1]+(y+band)/k0:.0f}: {v:.0%} mismatch')
flat=Image.new('RGBA',rn.size,(*map(int,bg),255)); flat.alpha_composite(rn)
A=put(np.asarray(norm(Image.fromarray(sh.astype('uint8')),b0,k0,3)),0); B=put(np.asarray(norm(flat.convert('RGB'),b1,k1,3)),dx)
O=np.full((H,W,3),255,'uint8'); O[P&Q]=(190,190,190); O[P&~Q]=(220,40,40); O[Q&~P]=(40,80,220)
Image.fromarray(np.concatenate([A,B,O],1)).save(a.out)

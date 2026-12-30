"""Look at a new sheet: find the figures, print their boxes/centres and palette, save a gridded zoom of each for tracing.
python measure.py SHEET.png OUTDIR [--thr 24] [--box x0,y0,x1,y1 ...]     (needs numpy, pillow, scipy)
Without --box, every tall connected figure is reported. Pass boxes when panels, frames or captions confuse it."""
import argparse, os, json, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
from figmask import figure, background
p=argparse.ArgumentParser(); p.add_argument('sheet'); p.add_argument('out'); p.add_argument('--thr',type=float,default=24); p.add_argument('--box',action='append')
a=p.parse_args(); os.makedirs(a.out,exist_ok=True); im=Image.open(a.sheet).convert('RGB'); A=np.asarray(im,float); H,W=A.shape[:2]
def fg(c):
    bg=background(c); return nd.binary_opening(figure(c,a.thr,bg)),bg
boxes=[tuple(map(int,b.split(','))) for b in a.box or []]
if not boxes:
    m,_=fg(A); l,n=nd.label(nd.binary_closing(m,iterations=2)); 
    for s in nd.find_objects(l):
        h,w=s[0].stop-s[0].start,s[1].stop-s[1].start
        if h>H*.3 and w<h*.9: boxes.append((max(0,s[1].start-8),max(0,s[0].start-8),min(W,s[1].stop+8),min(H,s[0].stop+8)))
out=[]
for i,b in enumerate(sorted(boxes)):
    c=A[b[1]:b[3],b[0]:b[2]]; m,bg=fg(c); l,n=nd.label(m); z=nd.sum(m,l,range(1,n+1)); m=np.isin(l,1+np.where(z>z.max()*.03)[0]); y,x=np.where(m)
    top,foot=b[1]+y.min(),b[1]+y.max()+1; hd=m[y.min():y.min()+max(4,(y.max()-y.min())//10)]; cx=b[0]+np.where(hd)[1].mean()
    q=Image.fromarray(c[m].astype('uint8')[None]).quantize(12,kmeans=3); pal=q.getpalette()[:36]; cnt=sorted(q.getcolors(),reverse=True); cols=['#%02x%02x%02x'%tuple(pal[3*k:3*k+3]) for _,k in cnt if 3*k+2<len(pal)]
    out.append(dict(box=list(map(int,b)),head=int(top),foot=int(foot),cx=round(float(cx),1),palette=cols)); print(i,out[-1])
    s=max(1,min(8,int(1800/(b[3]-b[1])))); 
    for tag,bb,k in(('full',b,s),('head',(b[0],top-6,b[2],int(top+(foot-top)*.22)),s*4)):
        g=im.crop(bb).resize(((bb[2]-bb[0])*k,(bb[3]-bb[1])*k),3); d=ImageDraw.Draw(g); st=20 if tag=='full' else 5
        for v in range(-(-bb[0]//st)*st,bb[2],st): d.line([((v-bb[0])*k,0),((v-bb[0])*k,g.height)],fill=(0,200,255) if v%(st*5)==0 else (90,130,150)); (v%(st*2)==0) and d.text(((v-bb[0])*k+2,1),str(v),fill=(255,0,200))
        for v in range(-(-bb[1]//st)*st,bb[3],st): d.line([(0,(v-bb[1])*k),(g.width,(v-bb[1])*k)],fill=(0,200,255) if v%(st*5)==0 else (90,130,150)); d.text((2,(v-bb[1])*k+1),str(v),fill=(255,0,200))
        g.save(f'{a.out}/fig{i}_{tag}.png')
json.dump(out,open(a.out+'/figures.json','w'),indent=1)

"""System Python. Lift the drawn hair (dark strands, highlights) off the sheet for projection.
python hair_ref.py SHEET -> model/ref_hair_{front,side,back}.png (R=dark, G=highlight), 110 px windows at 14x."""
import sys,os,numpy as np
from PIL import Image
from scipy import ndimage as nd
HERE=os.path.dirname(os.path.abspath(__file__)); A=np.asarray(Image.open(sys.argv[1]).convert('RGB'),float); K=14
g=(np.arange(110*K)+.5)/K; X,Y=np.meshgrid(g,g+35)
def grab(sx,sy): return np.stack([nd.map_coordinates(A[...,c],[sy-.5,sx-.5],order=3,mode='nearest') for c in range(3)],-1)
W=dict(front=135,side=376,back=599)
for v,x0 in W.items():
    if v=='front': sx,sy=(x0+X-190.5)/.678+875.75,202+(Y-145.5)/.678       # the larger expression panel
    else: sx,sy=x0+X,Y
    a=grab(sx,sy); r,gg,b=a[...,0],a[...,1],a[...,2]; l=a.mean(2)
    m=(l<100)&(r>b-1)&(r-b<34); m=nd.binary_opening(m,iterations=4); lb,n=nd.label(nd.binary_closing(m,iterations=8)); z=nd.sum(m,lb,range(1,n+1)); m=nd.binary_fill_holes(lb==1+np.argmax(z))&(l<112)
    inn=nd.binary_erosion(m,iterations=11); q=l[inn]; p=np.percentile(q,[5,20,50,80,95,99]); print(v,inn.sum(),p.round(),a[inn].mean(0).round())
    s=nd.gaussian_filter(l,2); med=p[2]
    dark=np.clip((37-s)/19,0,1); hi=np.clip((s-47)/20,0,1)*.8      # absolute levels: the nape really is darker
    i=nd.distance_transform_edt(~inn,return_distances=False,return_indices=True); o=np.stack([dark[tuple(i)],hi[tuple(i)]*inn,inn],-1)
    Image.fromarray((o*255).astype('uint8')).save(f'{HERE}/ref_hair_{v}.png')

"""Redraw a small sneaker as crisp line art: side, front (toe) and back (heel), all seen straight along or across the foot.
python draw_shoe.py OUTDIR        Copy this file and change the points to the sheet's own; every number is a sheet pixel.
Side: sheet columns/rows. Front and back: px from the foot's centre line (image-left = outer side in front, inner side in back) and sheet rows.
Lines that cross from one picture to the next (sole line, heel panel) must meet at the same row."""
import sys, os
import numpy as np
from PIL import Image, ImageDraw
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True); S=24
UP,LAV,GREY,INK,SOLE,HI='#e4e2e9','#bcb6c7','#8d889a','#3a3643','#efedf2','#f4f3f7'
def curve(P,n=24):
    P=np.array(P,float); Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); o=[]
    for i in range(1,len(Q)-2):
        t=np.linspace(0,1,n)[:,None]; a,b,c,d=Q[i-1:i+3]; o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t**2+(3*b-a-3*c+d)*t**3))
    return np.vstack(o)
class Pic:
    def __init__(s,x0,x1,y0,y1): s.o=np.array([x0,y0]); s.im=Image.new('RGB',(int((x1-x0)*S),int((y1-y0)*S)),UP); s.d=ImageDraw.Draw(s.im)
    def p(s,P): return [tuple(q) for q in (np.array(P,float)-s.o)*S]
    def fill(s,P,c,smooth=False): s.d.polygon(s.p(curve(P) if smooth else P),fill=c)
    def line(s,P,w=.55,c=INK):
        w=w if c!=INK or w>1.2 else w*1.55; q=s.p(curve(P) if len(P)>2 else P); r=w*S/2; s.d.line(q,fill=c,width=max(1,int(w*S)))
        for x,y in q[::3]+[q[-1]]: s.d.ellipse([x-r,y-r,x+r,y+r],fill=c)
    def save(s,f): s.im.resize((s.im.width//2,s.im.height//2),Image.LANCZOS).save(OUT+'/'+f)
    def sole(s,x0,x1,L):                             # L = the dark line between upper and sole
        s.fill([*curve(L),(x1,830),(x0,830)],SOLE); s.line(L,1.25)
# ---- side
a=Pic(352,476,750,816)
a.fill([(350,750),(376,750),(374,781),(381,790),(385,800),(350,800)],LAV)                      # heel counter in shade
a.fill([(374,781),(388,777),(402,766),(396,781),(380,784)],LAV)                                 # shade under the ankle collar
a.fill([(363,800),(362.5,793),(366,787.5),(372,786),(377,789),(380,795),(381,800)],HI,True)     # light heel patch
a.fill([(368,780.5),(377,780.5),(383,787),(388,800),(381,800),(377,789)],GREY); a.line([(368,780.5),(376,787.5),(381.5,800)]); a.line([(377,780.5),(384,788),(388,800)])
a.line([(377,781),(388,777),(398,770),(403,765)],.5)
a.line([(380,784.5),(392,783.8),(403,782.3),(411,784.5),(417,787.5)],.6); a.line([(380,782.5),(392,782),(403,780.5)],.35,GREY)
a.line([(417,787.5),(427,789),(431,787),(434,782.5),(437,780.5)],.6); a.line([(417,787.5),(411.5,793),(409.5,800)],.6)
a.line([(434.5,783),(433,788),(433,793)],.5); a.line([(419.5,801),(421,796.5),(425,793.6),(440,793.2),(452,792),(463,789.8)],.6)
a.line([(403,765),(405,769.5),(408.5,773.5),(418,767.5)],.55); a.line([(409,765),(413,769.5)],.45); a.line([(418,767.5),(425,773),(437,780.5)],.55)
for i in range(5): x,y=414.5+i*4.1,771+i*2.9; a.line([(x,y),(x+4.2,y-1.2)],1.9,INK); a.line([(x,y),(x+4.2,y-1.2)],1.0,HI)
a.line([(413,773),(420,779),(430,786)],.45)
a.sole(350,478,[(350,797.6),(372,798),(392,799),(412,800.2),(432,800.6),(452,799.6),(478,797.6)])
a.line([(350,808.6),(372,809.2),(391,809.6)],.35,GREY); a.line([(409,810),(440,810.2),(478,807)],.35,GREY); a.fill([(391,816),(393,809.3),(398,807.7),(403,807.9),(407,810),(409,816)],'#5b5666',True); a.save('shoe_side.png')
# ---- back (heel)
b=Pic(-24,24,750,816); b.fill([(-24,750),(24,750),(24,800),(-24,800)],LAV)
P=[(-13.5,800),(-13,792),(-10.5,786.5),(-6,783.8),(0,783.3),(6,783.8),(10.5,786.5),(13,792),(13.5,800)]; b.fill(P,HI,True); b.line(P,.6)
b.line([(-6,783.8),(-6.6,775),(-7,765)],.45); b.line([(6,783.8),(6.6,775),(7,765)],.45)          # heel tab
b.fill([(-10,794),(0,795),(10,794),(12,798),(-12,798)],UP,True); b.sole(-26,26,[(-26,797.6),(-10,798),(0,798.2),(10,798),(26,797.6)])
b.fill([(-26,799.4),(-14,799.4),(-14,816),(-26,816)],'#d3cfdb'); b.fill([(14,799.4),(26,799.4),(26,816),(14,816)],'#d3cfdb'); b.line([(-26,808.6),(0,809),(26,808.6)],.35,GREY); b.save('shoe_back.png')
# ---- front (toe)
c=Pic(-24,24,750,816); c.fill([(-6.5,750),(6.5,750),(8,768),(10.5,784),(-10.5,784),(-8,768)],'#d6d3de')
for q in(-1,1): c.line([(q*6.5,757),(q*8,768),(q*10.5,784)],.55)
c.fill([(-5.5,755),(5.5,755),(6,763),(-6,763)],HI); c.line([(-6,763),(0,763.8),(6,763)],.5)
for i in range(5): y=766.5+i*3.7; w=7.2+i*.8; c.line([(-w,y),(0,y+.9),(w,y)],2.4,INK); c.line([(-w,y),(0,y+.9),(w,y)],1.35,HI)
c.line([(-13,787.5),(-8,785),(0,784.2),(8,785),(13,787.5)],.6); c.line([(-24,789.8),(-14,791.8),(0,792.8),(14,791.8),(24,789.8)],.6)
c.sole(-26,26,[(-26,797.6),(-10,799),(0,799.4),(10,799),(26,797.6)]); c.line([(-26,807),(0,809),(26,807)],.35,GREY); c.save('shoe_front.png')

"""Standing pose for parts modelled in the drawn pose. Every function maps finished vertices (picture px) to offsets; drawings stay glued on
through the 'rest' attribute. Tables are [source row, shift in px]. Axis = body centre column."""
import numpy as np
X0,Z,AX=520,1518,521
def tab(r,T): T=np.array(T,float); return np.interp(r,T[:,0],T[:,1])
def ease(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def smooth(r,T,w=22): return sum(tab(r+d*w,T)*c for d,c in((-1,.25),(0,.5),(1,.25)))
def off(P,dx,dz=0,dy=0): o=np.zeros_like(P); o[:,0]=dx; o[:,1]=dy; o[:,2]=dz; return o
ARM_L=[(300,0),(400,-4),(500,-6),(557,-10),(630,-18),(700,-29),(800,-34)]
ARM_R=[(280,22),(400,27),(503,33),(560,24),(611,25),(683,24),(740,26),(820,28)]; LIFT=18            # his other shoulder was drawn lower and turned away
def armL(P): return off(P,smooth(Z-P[:,2],ARM_L))
def armR(P): return off(P,smooth(Z-P[:,2],ARM_R),LIFT)
def upper(P): r=Z-P[:,2]; w=ease((P[:,0]-40)/90)*ease((r-200)/45)*ease((560-r)/230); return off(P,22*w,LIFT*w)
LEG_L=[(640,0),(760,-8),(860,-10),(950,-13),(1000,-13),(1040,-4),(1070,5),(1136,3),(1200,10),(1300,17),(1385,25),(1430,25)]
LEG_R=[(640,0),(860,0),(950,2),(1070,12),(1136,22),(1200,32),(1300,34),(1385,32),(1430,32)]
MID=[(590,545),(700,548),(760,561),(860,537),(950,530),(1040,522),(1140,505)]
def legL(P): return off(P,smooth(Z-P[:,2],LEG_L))
def legR(P): return off(P,smooth(Z-P[:,2],LEG_R))
def pants(P): r=Z-P[:,2]; w=ease((P[:,0]+X0-tab(r,MID)+14)/28); return off(P,smooth(r,LEG_L)*(1-w)+smooth(r,LEG_R)*w)
def footL(P): a=np.radians(-9); hx,hy=327-X0,54; x,y=P[:,0]-hx,P[:,1]-hy; return off(P,x*np.cos(a)-y*np.sin(a)-x+24,0,x*np.sin(a)+y*np.cos(a)-y-6)
# --- cloth: remap each row from its drawn edges to hanging edges
F0=[(575,430),(603,404),(700,345),(800,284),(860,200),(958,50),(1046,-4),(1310,-4)]; F1=[(598,550),(760,516),(846,498),(870,420),(945,330),(985,280),(1130,222),(1300,216)]
G0=[(575,418),(603,404),(700,389),(800,374),(900,358),(1046,345),(1310,338)]; G1=[(598,550),(760,520),(846,500),(945,462),(1130,432),(1300,424)]
def front(x,z): r=Z-z; a,b=smooth(r,F0),smooth(r,F1); u=(x+X0-a)/(b-a); return smooth(r,G0)+u*(smooth(r,G1)-smooth(r,G0))-X0
def front_y(x,z): # lies on hip, then stands off the thigh; wraps back round the outer side
    r=Z-z; c=smooth(r,[(600,525),(700,505),(800,470),(1000,425),(1300,398)]); h=smooth(r,[(600,126),(700,122),(800,104),(1000,92),(1300,88)]); d=smooth(r,[(600,79),(760,86),(1000,84),(1300,74)]); u=(x+X0-c)/h
    return -d*np.sqrt(np.clip(1-u*u,0.02,1))+30*np.clip(-.9-u,0,1)+4*np.sin(x*.09+r*.004)*np.clip((r-700)/300,0,1)
def right(x,z): r=Z-z; return x+smooth(r,[(700,0),(800,-8),(860,-24),(950,-58)])
CXL=[(238,420),(258,362),(300,374),(360,384),(440,392),(520,402),(575,405),(700,392),(800,375),(900,350),(1000,330),(1200,300),(1400,284)]
CXR=[(238,600),(255,640),(270,662),(360,656),(440,648),(520,640),(575,639),(700,652),(800,669),(900,694),(1000,714),(1200,744),(1400,760)]
CAPE=[(362,258),(395,244),(430,238),(590,238),(640,250),(662,268),(656,360),(648,440),(640,520),(639,575),(652,700),(669,800),(694,900),(714,1000),(744,1200),(757,1348),(743,1302),(728,1362),(716,1292),(694,1264),(668,1302),(640,1354),(622,1292),(596,1270),(572,1336),(548,1374),(534,1302),(510,1264),(484,1312),(462,1370),(446,1298),(420,1264),(398,1320),(378,1364),(360,1292),(338,1264),(318,1332),(292,1388),(287,1300),(300,1200),(330,1000),(350,900),(375,800),(392,700),(405,575),(402,520),(392,440),(384,360),(374,300)]
# --- front panels for the hanging pose, outlines in final position (the blown ones cannot be squashed into shape)
PL=[(596,407),(660,396),(760,380),(860,364),(960,352),(1070,344)]; PR=[(596,549),(680,535),(760,520),(846,502),(950,484),(1140,462)]
PANEL=[(407,596),(549,598),(535,680),(520,760),(502,846),(484,950),(470,1060),(462,1150),(440,1098),(424,1132),(404,1072),(384,1104),(368,1040),(344,1072),(352,960),(364,860),(380,760),(396,660)]
SIDE=[(622,592),(654,592),(666,680),(675,760),(682,860),(690,960),(700,1090),(684,1040),(672,1066),(660,1000),(650,900),(642,800),(633,700)]
def src(x,r): # final column -> column in the drawing, used near the belt only
    a,b=tab(r,PL),tab(r,PR); return tab(r,F0)+(x-a)/(b-a)*(tab(r,F1)-tab(r,F0))

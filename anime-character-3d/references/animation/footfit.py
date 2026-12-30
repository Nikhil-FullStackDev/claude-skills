"""Kicking foot from heel and toe tip in the enlarged clip (clipzoom.py): ankle angles (turn, point, tilt in deg) for a whole swing at once, inside a human ankle's range and changing evenly.
A swing that leads with the heel (hook kick) lets the toes trail; a foot simply stretched along the leg shoots out of the picture. Prints entries for boots.KEY. python anim/footfit.py body.npz"""
import sys,numpy as np; sys.path.insert(0,'anim'); import boots; from scipy.optimize import least_squares; from marks import load,J
z=np.load(sys.argv[1]); B=[str(b) for b in z['bones']]; H=z['heads'].astype(float); G=z['G'].astype(float); fo,g=z['f'],z['g']; ms=np.load('anim/work/mesh.npz'); M=load()
# frame: (heel, toe tip) in clip pixels, None = not to be seen
SEE={'R':[{202:None,203:None,204:None,205:(None,(622,150)),206:((447,60),(515,28)),207:((230,54),(266,6)),208:((148,138),(120,93)),209:None,210:None,211:None,212:None,213:None},
          {261:None,262:((330,160),(296,144)),263:((334,74),(328,17)),264:((478,50),(518,8)),265:((568,139),(613,105)),266:((585,215),(604,196)),267:None}]}
def px(P,f): d=3.5+P[...,1]; return np.stack([384+fo[f]*P[...,0]/d,g[f]-fo[f]*.55/3.5-fo[f]*(P[...,2]-.55)/d],-1)
for s,runs in SEE.items():
    a0=H[B.index('foot'+s)]; S=[ms[k].astype(float) for k in('Sole_R','Sole_L') if (ms[k][:,0].mean()<0)==(s=='R')][0]; t=S@boots.TR[s]; heel,toe=S[t<np.percentile(t,4)].mean(0),S[t>np.percentile(t,97)].mean(0)
    for run in runs:
        F=sorted(run); n=len(F); Rk=[G[f,B.index('shin'+s),:3,:3] for f in F]; A=[G[f,B.index('foot'+s),:3,:3]@a0+G[f,B.index('foot'+s),:3,3] for f in F]
        at=lambda x,i,p:A[i]+Rk[i]@boots.join(s,*x[i])@(p-a0); st=np.array([boots.split(s,Rk[i].T@G[f,B.index('foot'+s),:3,:3]) for i,f in enumerate(F)])
        def res(x):
            x=x.reshape(n,3); r=[]
            for i,f in enumerate(F):
                k=3.5/fo[f]*100; v=run[f]
                if v is None:
                    q=np.array(M[f]['p'],float)[J.index('T'+s)] if f in M else [np.nan]*2
                    r+=list((px(at(x,i,toe),f)-q)*k/14) if np.isfinite(q[0]) else [0,0]; r+=[0,0]
                else:
                    for p,q,w in((heel,v[0],6.),(toe,v[1],5.)): r+=list((px(at(x,i,p),f)-np.array(q))*k/w) if q else [0,0]
            r+=list((np.diff(x,2,axis=0)/[14,18,14]).ravel())+list((np.diff(x,axis=0)/[30,35,30]).ravel()); lo,hi=np.array([-28,-15,-30]),np.array([28,62,30]); r+=list((np.maximum(lo-x,0)/2).ravel())+list((np.maximum(x-hi,0)/2).ravel())+list(((x-[0,35,0])/60).ravel()); return np.array(r)
        o=min((least_squares(res,x0.ravel()) for x0 in(st,np.tile([0,30.,0],(n,1)),np.tile([-15,10.,15],(n,1)),np.tile([15,10.,-15],(n,1)))),key=lambda o:o.cost); x=o.x.reshape(n,3)
        print(s,'cost %.1f'%o.cost,'    '+','.join('%d:(%d,%d,%d)'%(f,*np.round(x[i])) for i,f in enumerate(F)))
        for i,f in enumerate(F): print('  ',f,'toe %s clip %s before %s'%(np.round(px(at(x,i,toe),f)).astype(int),run[f][1] if run[f] else '-',np.round(px(at(st,i,toe),f)).astype(int)),'heel',np.round(px(at(x,i,heel),f)).astype(int),run[f][0] if run[f] else '-')

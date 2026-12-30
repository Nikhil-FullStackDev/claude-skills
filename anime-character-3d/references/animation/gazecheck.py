"""Does he look at what he hits? Face against the direction from his eyes to the target of each strike (AIM in gaze.py), and the turn of the neck against the chest. python anim/gazecheck.py [npz] [list]"""
import sys,numpy as np; sys.path.insert(0,'anim'); from gaze import AIM,target,ang,wr
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); y,p=ang(-G[:,B.index('head'),:3,1]); yc,_=ang(-G[:,B.index('chest'),:3,1]); T=target(); N=['punches and palm','high kick','spinning kick','ground kick','jump kick 1','jump kick 2','last punches and palm']
for n,A in zip(N,AIM):
    F=range(A[0][0],A[-1][0]+1); e=[wr(y[f]-T[f][0]) for f in F]; q=[p[f]-T[f][1] for f in F]; k=int(np.argmax(np.abs(e))); print('%-22s %d-%d off sideways: median %.0f worst %.0f at %d | up/down: median %.0f worst %.0f | neck at most %.0f'%(n,F[0],F[-1],np.median(np.abs(e)),abs(e[k]),F[k],np.median(np.abs(q)),np.abs(q).max(),max(abs(wr(y[f]-yc[f])) for f in F)))
print('face pitch, calm %.0f, last stance %.0f | fastest head turn deg/frame %.0f at %d'%(np.median(p[62:143]),np.median(p[320:361]),np.abs(wr(np.diff(y)))[62:].max(),63+np.abs(wr(np.diff(y)))[62:].argmax()))
if len(sys.argv)>2: [print(f,*[round(v) for v in(y[f],p[f],wr(y[f]-yc[f]))],T.get(f)) for f in eval(sys.argv[2])]

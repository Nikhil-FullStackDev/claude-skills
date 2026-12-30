"""Every marked joint more than 5 % off: finished rig, and the solver before (fit) for the same joint. python anim/misses.py"""
import sys,numpy as np; sys.path.insert(0,'anim'); from marks import load,J; from score import pose; from collections import Counter
M=load(); z=np.load('anim/work/fit.npz'); X=z['X']; fr=list(z['fr']); N=[str(q) for q in z['N']]; o=[]
def sol(f,j):
    if j not in N: return None
    i=fr.index(f); x=X[i,N.index(j)]; d=3.5+x[1]; return np.array([384+z['f'][i]*x[0]/d, z['g'][i]-z['f'][i]*(x[2]-.55)/d])
for f in M:
    p,h=pose(f)
    for k,j in enumerate(J):
        e=np.linalg.norm(p[k]-M[f]['p'][k])/h*100
        if e>5: q=sol(f,j); o.append((f,j,e,np.linalg.norm(q-M[f]['p'][k])/h*100 if q is not None else -1,(p[k]-M[f]['p'][k])/h*100))
print(len(o),Counter(j for _,j,*_ in o).most_common(),'solver already off:',sum(a[3]>5 for a in o)); c=0
for f in sorted({a[0] for a in o}): print(f,'  '.join('%s %.0f(%.0f) %+.0f%+.0f'%(j,e,s,*d) for ff,j,e,s,d in o if ff==f))

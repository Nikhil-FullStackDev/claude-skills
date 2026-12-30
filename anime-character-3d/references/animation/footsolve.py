"""Heading correction of standing feet (turn on the floor) so that ankle -> toe has the direction seen in the clip. Writes anim/footyaw.json"""
import sys,json,numpy as np; sys.path.insert(0,'anim')
from marks import load,J; from rest import R
from scipy.ndimage import median_filter,gaussian_filter1d
K=load(); i={j:k for k,j in enumerate(J)}; z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); fo,g=z['f'],z['g']; o={}
def px(w,f): d=3.5+w[...,1]; return np.stack([384+fo[f]*w[...,0]/d,g[f]-fo[f]*.55/3.5+fo[f]*(.55-w[...,2])/d],-1)
def stand(s,f): return not((s=='R' and (185<=f<=197 or 201<=f<=214)) or (220<=f<=233 and s=='R') or 236<=f<=250 or 256<=f<=272 or (s=='L' and 185<=f<=188))
T=np.radians(np.arange(-45,46)); rest=[]
for s in 'RL':
    m=B.index('foot'+s); ks=[];v=[]; old=json.load(open('anim/footyaw.json'))[s] if '--more' in sys.argv else None
    for f in sorted(K):
        a,t=K[f]['p'][i['A'+s]],K[f]['p'][i['T'+s]]
        if np.isnan(a+t).any() or not stand(s,f): continue
        M=G[f,m]; A=M[:3,:3]@R['A'+s]+M[:3,3]; d=M[:3,:3]@(R['T'+s]-R['A'+s]); q=np.stack([d[0]*np.cos(T)-d[1]*np.sin(T),d[0]*np.sin(T)+d[1]*np.cos(T),d[2]+0*T],-1); u=px(A+q,f)-px(A,f); w=t-a
        an=np.degrees(np.abs(np.arctan2(u[:,0]*w[1]-u[:,1]*w[0],u@w))); H=1.85*fo[f]/3.5; ln=np.abs(u[:,0]-w[0])/H*100; c=an+3*ln+.15*np.abs(np.degrees(T)); k=c.argmin(); ks.append(f); v.append(np.degrees(T[k])); rest.append((s,f,round(an[45]),round(an[k])))
    v=np.array(v); v=median_filter(v,5); full=np.interp(np.arange(361),ks,v); mask=np.array([stand(s,f) for f in range(361)],float); full=gaussian_filter1d(full,1.5)*mask; o[s]=(full if old is None else np.array(old)+.8*full).round(1).tolist(); print(s,'turn per frame',{f:int(full[f]) for f in range(62,361,9)})
json.dump(o,open('anim/footyaw.json','w')); print('angle error now -> best, median',np.median([r[2] for r in rest]),np.median([r[3] for r in rest]))

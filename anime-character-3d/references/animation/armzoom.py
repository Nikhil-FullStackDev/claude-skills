"""Clip with the model's arm lines drawn on it (R orange, L green; circles = marks read from the clip) next to the model. python anim/armzoom.py "FRAMES" out.png cols"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim'); from rest import R; from marks import load,J; r=dict(R); M=load()
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); fo,g=z['f'].astype(float),z['g'].astype(float); F=eval(sys.argv[1]); nc=int(sys.argv[3]); TS=int(sys.argv[4]) if len(sys.argv)>4 else 300; T=[]; BG=np.array([190,170,150.])
def px(f,b,p): i=B.index(b); c=G[f,i,:3,:3]@np.array(r[p],float)+G[f,i,:3,3]; d=3.5+c[1]; return np.array([384+fo[f]*c[0]/d,g[f]-fo[f]*.55/3.5+fo[f]*(.55-c[2])/d]),c[1]
for f in F:
    L={s:[px(f,'uparm'+s,'S'+s),px(f,'uparm'+s,'E'+s),px(f,'forearm'+s,'F'+s)] for s in 'RL'}; q=np.array([a[0] for s in 'RL' for a in L[s]]); c=(q.min(0)+q.max(0))/2; h=max((q.max(0)-q.min(0)).max()/2*1.25,.36*fo[f]/3.5); k=TS/(2*h); W=np.array([[k,0,-(c[0]-h)*k],[0,k,-(c[1]-h)*k]]); w=lambda p:tuple(int(v) for v in (np.array(p)-(c-h))*k)
    a=cv2.convertScaleAbs(cv2.warpAffine(cv2.imread(f'anim/work/fr/{f:03d}.png'),W,(TS,TS),flags=cv2.INTER_CUBIC),alpha=1.4,beta=20); m=cv2.imread(f'anim/work/r/{f:03d}.png',-1); m=(cv2.resize(m,(768,512),interpolation=cv2.INTER_AREA) if m.shape[1]!=768 else m).astype(np.float32); al=m[...,3:]/255
    b=cv2.warpAffine(((m[...,:3]*1.6+22)*al+BG*(1-al)).clip(0,255).astype('uint8'),W,(TS,TS),flags=cv2.INTER_CUBIC,borderValue=BG.tolist())
    for s,col in(('R',(0,150,255)),('L',(0,230,0))):
        P=[w(e[0]) for e in L[s]]; cv2.line(a,P[0],P[1],col,2); cv2.line(a,P[1],P[2],col,2); cv2.putText(a,'%+d%+d'%tuple(np.round(np.diff([e[1] for e in L[s]])*100)),(4,TS-(8 if s=='R' else 26)),0,.5,col,1)
        if f in M:
            p=np.array(M[f]['p'],float)
            for j in 'SEF':
                v=p[J.index(j+s)]
                if not np.isnan(v).any(): cv2.circle(a,w(v),5,col,1)
    cv2.putText(a,str(f)+('' if f in M else ' -'),(4,20),0,.7,(0,0,255),2); a[:,-1]=0;b[:,-1]=255;a[-1]=0;b[-1]=255; T.append(np.hstack([a,b]))
while len(T)%nc: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+nc]) for i in range(0,len(T),nc)]))

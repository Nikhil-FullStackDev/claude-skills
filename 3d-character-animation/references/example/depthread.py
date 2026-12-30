"""What the picture says about depth: a limb that looks as long as it is lies across the view, a short one points at or away from the camera. python anim/depthread.py"""
import sys,numpy as np; sys.path.insert(0,'anim'); from marks import load,J
M=load(); z=np.load('anim/work/fit.npz'); N=list(z['N']); X=np.concatenate([np.repeat(z['X'][:1],62,0),z['X']]) if len(z['X'])<361 else z['X']; pad=lambda v:np.concatenate([np.repeat(v[:1],62,0),v]) if len(v)<361 else v; fo,g=pad(z['f']),pad(z['g'])
cam=np.array([0,-3.5,.55]); L=lambda a,b:np.median(np.linalg.norm(X[:,N.index(a)]-X[:,N.index(b)],axis=1)); lt,l1,l2,lf=L('N','P'),L('QR','KR'),L('KR','AR'),L('AR','TR'); print('trunk %.2f thigh %.2f shin %.2f foot %.2f'%(lt,l1,l2,lf))
def ray(f,q): hz=g[f]-fo[f]*.55/3.5; d=np.array([(q[0]-384)/fo[f],1,-(q[1]-hz)/fo[f]]); return d
def sol(o,d,l):   # points on the view line at distance l from o: near, far depth relative to o; nan->closest
    p=o-cam; a=d@d; b=p@d; c=p@p-l*l; D=b*b-a*c; r=np.sqrt(max(D,0)); return [cam+d*(b+s*r)/a for s in(-1,1)],np.sqrt(max(p@p-b*b/a,0))/l
if __name__=='__main__':
    for f in sorted(M):
        if not(186<=f<=275): continue
        p=np.array(M[f]['p'],float); P=X[f,N.index('P')]; dP=ray(f,p[J.index('P')]); P=cam+dP*(3.5+P[1]); r,k=sol(P,ray(f,p[J.index('N')]),lt); n=X[f,N.index('N')]-X[f,N.index('P')]; s=f"{f} trunk seen {100*min(k,9):3.0f}% lean if any {np.degrees(np.arccos(min(k,1))):2.0f} model {np.degrees(np.arctan2(n[1],n[2])):4.0f} |"
        for sd in 'RL':
            Q=X[f,N.index('Q'+sd)]; q=[p[J.index(j+sd)] for j in('K','A')]
            if np.isnan(q).any(): s+=f' {sd} -'; continue
            kk,ka=sol(Q,ray(f,q[0]),l1); aa,kb=sol(Q,ray(f,q[1]),l1+l2); km=X[f,N.index('K'+sd)]-Q; am=X[f,N.index('A'+sd)]-Q
            s+=f" {sd} thigh seen {100*ka:3.0f}% y {kk[0][1]-Q[1]:+.2f}/{kk[1][1]-Q[1]:+.2f} (now {km[1]:+.2f}); leg {100*kb:3.0f}% straight y {aa[0][1]-Q[1]:+.2f}/{aa[1][1]-Q[1]:+.2f} (now {am[1]:+.2f})"
        print(s)

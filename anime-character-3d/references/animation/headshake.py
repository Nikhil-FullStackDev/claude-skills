"""Does the head tremble? Second differences (frame to frame change of speed) of its turn, nod, tilt (deg) and of its place against the chest (cm). python anim/headshake.py [rig.npz]"""
import sys,numpy as np; from scipy.spatial.transform import Rotation as Ro
z=np.load(sys.argv[1] if len(sys.argv)>1 else __import__('os').environ.get('RIGNPZ','anim/work/rig.npz')); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); h=G[:,B.index('head')]; c=G[:,B.index('chest')]; J=z['heads'][B.index('head')]
R=h[:,:3,:3]; p=np.einsum('nij,j->ni',R,J)+h[:,:3,3]; f=-R[:,:,1]; u=R[:,:,2]; yaw=np.degrees(np.unwrap(np.arctan2(f[:,0],-f[:,1]))); nod=np.degrees(np.arcsin(np.clip(-f[:,2],-1,1))); rt=R[:,:,0]; tilt=np.degrees(np.arcsin(np.clip(-rt[:,2],-1,1)))
rel=np.einsum('nji,nj->ni',c[:,:3,:3],p-c[:,:3,3])*100
def rot2(R): q=Ro.from_matrix(R); d=(q[1:]*q[:-1].inv()).as_rotvec(degrees=True); return np.linalg.norm(np.diff(d,axis=0),axis=1)
a=rot2(R); ac=rot2(c[:,:3,:3]); pp=np.linalg.norm(np.diff(p*100,n=2,axis=0),axis=1); rr=np.linalg.norm(np.diff(rel,n=2,axis=0),axis=1)
def flips(x,t): d=np.diff(x); return int(((d[1:]*d[:-1]<0)&(np.minimum(abs(d[1:]),abs(d[:-1]))>t)).sum())
if __name__=='__main__':
    print('part of the clip | change of turning speed deg/frame2: head median 95% max (chest median) | head against chest cm: median 95% max | back-and-forth steps: turn nod tilt')
    for n,(i,j) in dict(calm=(64,142),punches=(143,184),kicks=(185,280),punches2=(281,312),end=(313,360)).items():
        s=slice(i-1,j-1); print(f'{n:9}{i}-{j}: {np.median(a[s]):.2f} {np.percentile(a[s],95):.2f} {a[s].max():.1f} ({np.median(ac[s]):.2f}) | {np.median(rr[s]):.2f} {np.percentile(rr[s],95):.2f} {rr[s].max():.1f} |',*[flips(x[i:j+1],.5) for x in(yaw,nod,tilt)])
    if len(sys.argv)>2:
        for f in eval(sys.argv[2]): print(f,'yaw %.1f nod %.1f tilt %.1f  rel %s'%(yaw[f],nod[f],tilt[f],rel[f].round(1)))

"""Error of the finished rig (not the solver) against joint marks, in % of body height on screen."""
import sys,numpy as np; sys.path.insert(0,'anim'); from marks import load,J; from rest import R
z=np.load(__import__('os').environ.get('RIG','anim/work/rig.npz')); B=list(z['bones']); G=z['G'].astype(float); fr=list(z['fr']); f_,g_=z['f'],z['g']
at=dict(H='head',N='chest',SR='uparmR',ER='forearmR',FR='handR',SL='uparmL',EL='forearmL',FL='handL',P='pelvis',KR='shinR',AR='footR',TR='footR',KL='shinL',AL='footL',TL='footL')
def pose(f):
    i=fr.index(f); o=[]
    for j in J: M=G[i,B.index(at[j])]; p=M[:3,:3]@R[j]+M[:3,3]; d=3.5+p[1]; o.append([384+f_[i]*p[0]/d,g_[i]-f_[i]*.55/3.5+f_[i]*(.55-p[2])/d])
    return np.array(o),1.85*f_[i]/3.5
def score(M,tag):
    E=np.array([np.linalg.norm(pose(f)[0]-M[f]['p'],axis=1)/pose(f)[1]*100 for f in M]); ks=list(M)
    ok=~np.isnan(E); V=E[ok]; print(tag,'frames',len(ks),'joints',V.size,'median %.1f%% mean %.1f%%'%(np.median(V),V.mean()),'| within 5%%: %.1f%%  within 10%%: %.1f%%'%((V<5).mean()*100,(V<10).mean()*100)); print('  per joint',{j:round(float(np.nanmean(E[:,i])),1) for i,j in enumerate(J)}); w=np.argsort(-np.nan_to_num(E).ravel())[:16]; print('  worst',[(ks[i//15],J[i%15],round(float(E.ravel()[i]),1)) for i in w]); return E
if __name__=='__main__': score(load(),'KEYS')

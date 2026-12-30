"""Held-out check: hides every 5th key (offset k), solves and rigs without it, scores only the hidden frames. python anim/holdout.py WORKDIR
Runs in copies, so the delivered motion is not touched. Reports all hidden frames, and the fast part of the clip separately."""
import sys,os,shutil,glob,subprocess
root=sys.argv[1]; K=5; ps=[]
RUN='''import sys,os; sys.path.insert(0,'anim'); import marks; full=marks.load(); ks=[k for k in full]; hid=set(ks[int(sys.argv[1])::5])-{ks[0],ks[-1]}
marks.load=lambda _l=marks.load:{k:v for k,v in _l().items() if k not in hid}
import runpy; sys.argv=['x']; runpy.run_path('anim/fit.py',run_name='__main__'); import shutil; sys.argv=['x','184','284']; runpy.run_path('anim/legpath.py',run_name='__main__'); shutil.copy('anim/work/fit.npz','anim/work/fit_before_arms.npz'); runpy.run_path('anim/armpath.py',run_name='__main__'); sys.argv=['x']; runpy.run_path('anim/rig.py',run_name='__main__')
import numpy as np, score; o=[]
for f in sorted(hid):
    p,h=score.pose(f); e=np.linalg.norm(p-full[f]['p'],axis=1)/h*100; o+=[(f,j,v) for j,v in enumerate(e) if v==v]
np.save('res.npy',np.array(o)); print('DONE')'''
def go(k):
    d=f'{root}/h{k}'; os.makedirs(d+'/anim/work',exist_ok=True)
    for f in glob.glob('anim/*.py'): shutil.copy(f,d+'/anim/')
    shutil.copy('anim/work/mesh.npz',d+'/anim/work/'); open(d+'/run.py','w').write(RUN); return subprocess.Popen([sys.executable,'-W','ignore','run.py',str(k)],cwd=d,stdout=open(d+'/log.txt','w'),stderr=subprocess.STDOUT)
for a in range(0,K,2):
    q=[go(k) for k in range(a,min(a+2,K))]; [p.wait() for p in q]
import numpy as np; J='H N SR ER FR SL EL FL P KR AR TR KL AL TL'.split(); A=[]
for k in range(K):
    if os.path.exists(f'{root}/h{k}/res.npy'): A.append(np.load(f'{root}/h{k}/res.npy'))
    else: print('fold',k,'FAILED',open(f'{root}/h{k}/log.txt').read()[-600:])
A=np.vstack(A); s=lambda a,t:print(t,'frames',len(set(a[:,0])),'joints',len(a),'median %.1f%% | within 5%%: %.1f%%  within 10%%: %.1f%%'%(np.median(a[:,2]),(a[:,2]<5).mean()*100,(a[:,2]<10).mean()*100))
s(A,'HIDDEN all'); m=(A[:,0]>=143)&(A[:,0]<=312); s(A[~m],'calm part'); s(A[m],'fight part')
print('per joint within 5%:',{J[j]:round(float((A[A[:,1]==j,2]<5).mean()*100)) for j in range(15)})
F={f:(A[A[:,0]==f,2]<5).mean()*100 for f in set(A[:,0])}; print('weakest frames',[(int(f),round(F[f])) for f in sorted(F,key=F.get)[:24]])

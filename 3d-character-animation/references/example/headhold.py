"""Hidden-frame test of the head: every 5th marked frame is left out in turn, the head is fitted again and compared with the hidden eyes and chin (about 40 s)."""
import sys,numpy as np; sys.path.insert(0,'anim'); src=open('anim/rig.py',encoding='utf-8').read(); i=src.index("        HF=headfit("); ns={}
try: exec(compile(src[:i]+"        raise KeyboardInterrupt\n",'rig','exec'),ns)
except KeyboardInterrupt: pass
import headfit as H
if len(sys.argv)>1: H.KS=float(sys.argv[1])

fr,f,g,H_,hy,Rh=ns['fr'],ns['ft']['f'],ns['ft']['g'],ns['H_'],ns['hy'],ns['Rh']; M=H.load(); ks=[k for k in M]; must={76}; E=[]; hz=g-f*.55/3.5
import contextlib,io
for q in range(5):
    hid=[k for n,k in enumerate(ks) if n%5==q and k not in must]; H.load=lambda:{k:v for k,v in M.items() if k not in hid}
    with contextlib.redirect_stdout(io.StringIO()): R,h,x=H.fit(fr,f,g,H_,hy,Rh)
    P0=np.array([[H.X0-H.EYE_X,H.EYE_Y,H.EYE_Z],[H.X0+H.EYE_X,H.EYE_Y,H.EYE_Z],H.CHIN+[H.X0,0,0]])
    for k in hid: p=P0@R[k].T+h[k]; d=3.5+p[:,1]; uv=np.stack([384+f[k]*p[:,0]/d,hz[k]-f[k]*(p[:,2]-.55)/d],1); e=np.linalg.norm(uv-M[k][:3],axis=1)/(1.054*f[k]/f[76])*.24; E+=[(k,v) for v in e if v==v]
v=np.array([e for _,e in E]); print('hidden frames: %d eye and chin points, median %.2f%% of body height, within 2%%: %.1f, within 5%%: %.1f, max %.1f'%(len(v),np.median(v),(v<2).mean()*100,(v<5).mean()*100,v.max())); print('worst',[(k,round(float(e),1)) for k,e in sorted(E,key=lambda t:-t[1])[:10]])

v2={}; [v2.setdefault('calm' if k<143 or k>312 else 'action',[]).append(e) for k,e in E]; print('hidden marks, median / 95%%: '+'  '.join('%s %.2f / %.2f'%(a,np.median(b),np.percentile(b,95)) for a,b in v2.items()))

"""Composite the transparent frames on a plain studio backdrop with a floor shadow; write the solo and the side-by-side video."""
import cv2,numpy as np,subprocess,sys
z=np.load('anim/work/rig.npz'); B=list(z['bones']); G=z['G']; H=z['heads']; f_,g_=z['f'],z['g']; W,Hh=1536,1024; WK=z['walk']; sep=np.zeros((768,8,3),np.uint8)
def pipe(o,w,h): return subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','24','-i','-','-c:v','libx264','-crf','17','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',o],stdin=subprocess.PIPE)
o='output/dark_knight/fight/'; a=pipe(o+'fight_animation.mp4',W,Hh); b=pipe(o+'fight_side_by_side.mp4',1152*2+8,768); y=np.arange(Hh)[:,None]
yy,xx=np.mgrid[0:Hh,0:W].astype(np.float32)
for i in range(361):
    im=cv2.imread(f'anim/work/full4/{i:03d}.png',-1).astype(np.float32); hz=2*(g_[i]-f_[i]*.55/3.5); fd=2*f_[i]*.55/np.maximum(yy-hz,1); X_,Y_=(xx-768)*fd/(2*f_[i])+WK[i,0],fd-3.5+WK[i,1]; px,py=fd/(2*f_[i]),fd*fd/(2*f_[i]*.55)      # floor point behind every pixel, and its size there
    sky=np.array([150,128,112])+(np.array([205,188,176])-np.array([150,128,112]))*np.clip(y/hz,0,1)[...,None]; fl=np.array([128,112,102])+(np.array([92,80,74])-np.array([128,112,102]))*np.clip((y-hz)/(Hh-hz),0,1)[...,None]
    bg=np.broadcast_to(np.where((y>hz)[...,None],fl,sky),(Hh,W,3)).astype(np.float32).copy(); sh=np.zeros((Hh,W),np.float32)
    for n,r in(('pelvis',.42),('footR',.2),('footL',.2)):
        p=G[i,B.index(n)]@np.r_[H[B.index(n)],1]; d=3.5+p[1]; s=2*f_[i]/d; cx=2*(384+f_[i]*p[0]/d); cy=hz+s*.55; k=.5/(1+max(0,p[2]-(.95 if n=='pelvis' else .14))*2.5)
        sh=np.maximum(sh,k*np.clip(1.15-np.hypot((xx-cx)/(r*s),(yy-cy)/(r*s*.22)),0,1))
    for v,q in((X_,px),(Y_,py)):          # paving joints, so that the ground stays put while the camera travels
        e=np.abs((v/.8+.5)%1-.5)*.8; bg*=(1-.2*np.clip((.008+q-e)/q,0,1)*np.clip(.016/q,0,1)*np.clip(1.4-fd/9,0,1)*(yy>hz+1))[...,None]
    bg*=1-sh[...,None]; al=im[...,3:]/255; fr=(im[...,:3]*al+bg*(1-al)).clip(0,255).astype(np.uint8); a.stdin.write(fr.tobytes())
    c=cv2.resize(cv2.imread(f'anim/work/fr/{i:03d}.png'),(1152,768),interpolation=cv2.INTER_CUBIC); b.stdin.write(np.hstack([c,sep,cv2.resize(fr,(1152,768),interpolation=cv2.INTER_AREA)]).tobytes())
for q in(a,b): q.stdin.close(); assert q.wait()==0

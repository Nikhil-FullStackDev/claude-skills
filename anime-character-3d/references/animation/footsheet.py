"""Both boots enlarged, clip | finished model, from the side-by-side video. python anim/footsheet.py "FRAMES" out.png cols [tile]   Window: round both legs of the model and the marks."""
import sys,cv2,numpy as np; sys.path.insert(0,'anim')
F=eval(sys.argv[1]); C=int(sys.argv[3]); S=int(sys.argv[4]) if len(sys.argv)>4 else 300
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']; f_,g_=z['f'].astype(float),z['g'].astype(float)
v=cv2.VideoCapture('output/dark_knight/fight/fight_side_by_side.mp4'); D={}; i=0
while i<=max(F):
    ok,a=v.read()
    if i in F: D[i]=a
    i+=1
T=[]
for f in F:
    P=[]
    for b in('shinR','shinL','footR','footL','thighR','thighL'):
        p=G[f,B.index(b)]@np.r_[H[B.index(b)],1]; d=3.5+p[1]; P.append((1.5*(384+f_[f]*p[0]/d),1.5*(g_[f]-f_[f]*.55/3.5-f_[f]*(p[2]-.55)/d)))
    P=np.array(P); c=(P.min(0)+P.max(0))/2; h=(P.max(0)-P.min(0)).max()/2+75; o=[]
    for a in(D[f][:,:1152],D[f][:,-1152:]):
        a=cv2.copyMakeBorder(a,400,400,400,400,cv2.BORDER_CONSTANT); x,y=c+400; o.append(cv2.resize(a[int(y-h):int(y+h),int(x-h):int(x+h)],(S,S),interpolation=cv2.INTER_AREA))
    t=np.hstack(o); cv2.putText(t,str(f),(5,26),0,.9,(0,0,255),2); T.append(t)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

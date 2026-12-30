"""Fast look at the boots without a render: clip | model (boot, sole, shin guard drawn from the solved bones, sole red, its rim gold). python anim/footview.py "[(frame,'R'),...]" out.png cols [npz]"""
import sys,cv2,numpy as np; sys.path.insert(0,'anim')
L=eval(sys.argv[1]); C=int(sys.argv[3]); z=np.load(sys.argv[4] if len(sys.argv)>4 else 'anim/work/body.npz'); ms=np.load('anim/work/mesh.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads']; h=62; S=260; T=[]
def pix(f,p): d=3.5+p[:,1]; F=float(z['f'][f]); return np.stack([384+F*p[:,0]/d,float(z['g'][f])-F*.55/3.5-F*(p[:,2]-.55)/d],1),d
for f,s in L:
    m='LR'['RL'.index(s)]; P,Q,D=[],[],[]
    for n,b,c in(('Boot_'+m,'shin'+s,0),('Shoe_'+m,'foot'+s,1),('Sole_'+m,'foot'+s,2)):
        v=ms[n].astype(float); w=v@G[f,B.index(b),:3,:3].T+G[f,B.index(b),:3,3]
        E=ms['E_'+n]; mid=(w[E[:,0]]+w[E[:,1]])/2; w=np.r_[w,mid]; v=np.r_[v,(v[E[:,0]]+v[E[:,1]])/2]; col=np.zeros((len(w),3)); sh=.55+.45*np.clip((v[:,1:2]-v[:,1].min())/-np.ptp(v[:,1])+1,0,1)
        col[:]=(70,60,60) if c==0 else (120,105,100); col*=sh
        if c==2: col[:]=(60,190,235); col[v[:,2]<.006]=(60,60,200)
        P.append(w); Q.append(col)
    w,col=np.concatenate(P),np.concatenate(Q); p,d=pix(f,w); a_=G[f,B.index('foot'+s)]@np.r_[H[B.index('foot'+s)],1]; q,_=pix(f,a_[None,:3]); x,y=q[0]; y+=12; k=S/(2*h)
    im=cv2.copyMakeBorder(cv2.imread(f'anim/work/fr/{f:03d}.png'),200,200,200,200,cv2.BORDER_CONSTANT); M=cv2.getRotationMatrix2D((0,0),0,k); M[:,2]=[S/2-(x+200)*k,S/2-(y+200)*k]; a=cv2.warpAffine(im,M,(S,S),flags=cv2.INTER_CUBIC).astype(float); a=(255*np.clip(a/max(np.percentile(a,96),1),0,1)**.6).astype('uint8')
    o=np.full((S,S,3),225,np.uint8); pp=((p-[x,y])*k+S/2).round().astype(int)
    for i in np.argsort(-d): u,v=pp[i]; 0<=u<S and 0<=v<S and cv2.circle(o,(int(u),int(v)),2,col[i].tolist(),-1)
    t=np.hstack([a,o]); cv2.putText(t,f'{f}{s}',(5,22),0,.7,(0,200,0),2); T.append(t)
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[k:k+C]) for k in range(0,len(T),C)]))

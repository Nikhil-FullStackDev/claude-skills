"""facing.py "FRAMES" out.png : clip torso, enlarged, with a pixel grid; red = model's emblem, cyan = model's belt buckle (hollow when they face away)"""
import sys,cv2,numpy as np; z=np.load('anim/work/rig.npz'); ms=np.load('anim/work/mesh.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); fo,g=z['f'],z['g']
q=ms['Gold']; e=q[(q[:,1]<-.06)&(q[:,2]>1.27)&(q[:,2]<1.44)&(q[:,0]>.02)&(q[:,0]<.14)]; b=q[(q[:,1]<-.06)&(q[:,2]>1.12)&(q[:,2]<1.2)&(np.abs(q[:,0])<.08)]; EM,BU=e.mean(0),b.mean(0)
def pr(bn,p,f): M=G[f,B.index(bn)]; w=M[:3,:3]@p+M[:3,3]; d=3.5+w[1]; return np.array([384+fo[f]*w[0]/d,g[f]-fo[f]*.55/3.5+fo[f]*(.55-w[2])/d]),-M[:3,1]@np.array([w[0],w[1]+3.5,w[2]-.55])<0
if __name__=='__main__':
    print('emblem',EM.round(3),len(e),'buckle',BU.round(3),len(b)); T=[]; F=eval(sys.argv[1]); C=int(sys.argv[3])
    for f in F:
        a=cv2.convertScaleAbs(cv2.imread(f'anim/work/fr/{f:03d}.png'),alpha=1.6,beta=25); u,fu=pr('chest',EM,f); v,fv=pr('pelvis',BU,f); c=(u+v)/2; k=4.; S=440; x0,y0=c-S/k/2; o=cv2.warpAffine(a,np.float32([[k,0,-x0*k],[0,k,-y0*k]]),(S,S),flags=cv2.INTER_CUBIC)
        for t in range(0,768,10):
            for n,(p0,lim) in enumerate(((x0,768),(y0,512))):
                p=int((t-p0)*k)
                if 0<=p<S: (cv2.line(o,(p,0),(p,S),(255,255,255) if t%50 else (0,255,0),1) if n==0 else cv2.line(o,(0,p),(S,p),(255,255,255) if t%50 else (0,255,0),1)) if t%20==0 else None; t%20==0 and cv2.putText(o,str(t),(p+1,S-4) if n==0 else (1,p-1),0,.38,(0,255,255),1)
        for w,col,on in((u,(0,0,255),fu),(v,(255,255,0),fv)): cv2.circle(o,tuple(int(i) for i in (w-[x0,y0])*k),7,col,-1 if on else 2)
        cv2.putText(o,str(f),(S-80,30),0,1,(0,0,255),2); T.append(o)
    while len(T)%C: T.append(T[0]*0)
    cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+C]) for i in range(0,len(T),C)]))

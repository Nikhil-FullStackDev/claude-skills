import OpenImageIO as oiio, numpy as np, os
REF=os.environ.get('REF_PNG')
_a=oiio.ImageBuf(REF).get_pixels(oiio.FLOAT)[:,:,:3]*255
_fg=(_a[...,0]-_a[...,2]>25)
def _runs(m,gap=3,minw=15):
    i=np.where(m)[0]
    if len(i)==0:return[]
    sp=np.where(np.diff(i)>gap)[0]; s=np.r_[i[0],i[sp+1]];e=np.r_[i[sp],i[-1]]
    return [(a,b) for a,b in zip(s,e) if b-a>=minw]
def _med(v,k=5):
    v=np.asarray(v,float);p=np.pad(v,k//2,mode='edge');return np.array([np.median(p[i:i+k]) for i in range(len(v))])
def _sm(rows,v,cut=742):
    n=17;k=np.hanning(2*n+1);k/=k.sum();s=np.convolve(np.pad(v,n,mode='reflect',reflect_type='odd'),k,'valid')
    n=4;k=np.hanning(2*n+1);k/=k.sum();s2=np.convolve(np.pad(v,n,mode='reflect',reflect_type='odd'),k,'valid')
    w=np.clip((rows-cut+14)/22,0,1);return s*(1-w)+s2*w
def front_leg(top=425):
    R=[];D=[]
    for y in range(460,797):
        r=[(a+100-60,b+100-60) for a,b in _runs(_fg[y,40:335])]; r=[q for q in r if q[1]-q[0]>25]
        if len(r)>=2: R.append(y);D.append([r[0][0],r[0][1],r[-1][0],r[-1][1]])
    R=np.array(R);D=np.array(D,float); D=np.stack([_sm(R,_med(D[:,i])) for i in range(4)],1)
    # flat extension: into the pelvis at the top, straight cuff at the bottom
    up=np.arange(top,460); U=np.stack([np.interp(up,[top,460],[112.5,D[0,0]]),np.interp(up,[top,460],[199,D[0,1]]),np.interp(up,[top,460],[184,D[0,2]]),np.interp(up,[top,460],[270.5,D[0,3]])],1)
    k=R<=786; R,D=R[k],D[k]; dn=np.arange(787,803); L=np.array([[75.,125.,258.,307.5]]).repeat(len(dn),0)
    return np.r_[up,R,dn],*np.r_[U,D,L].T
def side_leg():
    R=[];D=[]
    for y in range(457,800):
        r=_runs(_fg[y,360:500])
        if r: r=max(r,key=lambda q:q[1]-q[0]); R.append(y);D.append([r[0]+360,r[1]+360])
    R=np.array(R);D=np.array(D,float); return np.r_[425,R,806],np.r_[397.,_sm(R,_med(D[:,0])),372],np.r_[481.5,_sm(R,_med(D[:,1])),438]

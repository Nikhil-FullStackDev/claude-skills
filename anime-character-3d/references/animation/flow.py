"""Where does the motion jump? World path of a joint, cm, and the share that is the whole body moving. python anim/flow.py npz "JOINT" first last"""
import sys,numpy as np
z=np.load(sys.argv[1]); B=[str(b) for b in z['bones']]; H=z['heads']; G=z['G'].astype(float); wk=z['walk']
def W(b): i=B.index(b); return 100*(np.einsum('nij,j->ni',G[:,i,:3,:3],H[i])+G[:,i,:3,3]+np.c_[wk,0*wk[:,0]])
if __name__=='__main__':
    b,a,c=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); p=W(b); v=np.diff(p,axis=0,prepend=p[:1])
    for f in range(a,c+1): print(f,b,'x y z %5.0f %5.0f %5.0f'%tuple(p[f]),'step %4.0f %4.0f %4.0f'%tuple(v[f]),'f %.0f walk %s'%(z['f'][f],(100*wk[f]).round().astype(int).tolist()))

"""In the air a body can only follow one smooth arc: hips up once, down once. The frame-by-frame solve lets them bob a few cm, and a leg that is already falling seems to rise again.
apply() moves the height (body and ground row of the clip camera together, so the picture stays) onto the smoothest path between take-off and landing."""
import numpy as np
AIR=[(236,251),(256,272)]
def apply(G,JR,dg,show=True):
    z=np.einsum('nj,j->n',G['pelvis'][:,2,:3],np.array(JR['pelvis']))+G['pelvis'][:,2,3]+dg; dg=dg.copy()
    for a,b in AIR:
        y=z[a:b+1]; n=len(y); D3=np.diff(np.eye(n),3,axis=0); W=np.full(n,1.); W[[0,1,-2,-1]]=400; q=np.linalg.solve(np.diag(W)+60*D3.T@D3,W*y); dg[a:b+1]+=q-y
        if show: print('AIR',a,b,'hips cm before',np.round(100*y).astype(int).tolist(),'after',np.round(100*q).astype(int).tolist())
    return dg

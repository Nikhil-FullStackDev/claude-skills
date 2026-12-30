"""apart.py alone on the last body solve. python anim/aparttest.py in.npz out.npz [first last]"""
import sys,numpy as np; sys.path.insert(0,'anim'); import apart
z=dict(np.load(sys.argv[1])); B=[str(b) for b in z['bones']]; G={b:z['G'][:,i].astype(float).copy() for i,b in enumerate(B)}; JR={b:z['heads'][i].astype(float) for i,b in enumerate(B)}
if len(sys.argv)>4: apart.WIN=[(int(sys.argv[3]),int(sys.argv[4]))]
apart.apply(G,JR,z['fr'] if 'fr' in z else np.arange(361)); z['G']=np.stack([G[b] for b in B],1); np.savez(sys.argv[2],**z)

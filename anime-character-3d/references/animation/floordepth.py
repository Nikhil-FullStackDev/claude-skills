"""Where a foot really stands: the picture row of an ankle on the floor fixes its distance from the camera. Marks against the model, relative to the hips (m, + = away from the camera / picture right). python anim/floordepth.py "FRAMES" npz [ankle height R] [L]"""
import sys,numpy as np; sys.path.insert(0,'anim'); from marks import load,J; M=load(); z=np.load(sys.argv[2]); B=[str(b) for b in z['bones']]; H=z['heads'].astype(float); G=z['G'].astype(float); fo,g=z['f'],z['g']
at=lambda b,f:G[f,B.index(b),:3,:3]@H[B.index(b)]+G[f,B.index(b),:3,3]
for f in eval(sys.argv[1]):
    P=at('pelvis',f); hz=g[f]-fo[f]*.55/3.5; o=[]
    for s in 'RL':
        a=at('foot'+s,f); p=np.array(M[f]['p'],float)[J.index('A'+s)] if f in M else [np.nan]*2; d=fo[f]*(.55-a[2])/(p[1]-hz); o.append('%s ankle h %.2f model (%+.2f %+.2f) clip (%+.2f %+.2f)'%(s,a[2],a[0]-P[0],a[1]-P[1],(p[0]-384)*d/fo[f]-P[0],d-3.5-P[1]))
    print(f,'hip z %.2f |'%P[2],' | '.join(o),'| f %.0f hz %.0f'%(fo[f],hz))

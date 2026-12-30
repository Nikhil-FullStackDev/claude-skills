"""Cape over the head? Top rows of the cape above the neck joint, measured along the chest (cm). python anim/capehead.py [npz]"""
import sys,numpy as np
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; H=z['heads'].astype(float); G=z['G'].astype(float); at=lambda b:np.einsum('nij,j->ni',G[:,B.index(b),:3,:3],H[B.index(b)])+G[:,B.index(b),:3,3]
C=G[:,B.index('chest'),:3,:3]; N=at('neck'); hd=at('head'); o={}
for r in(1,2,3):
    for c in range(7):
        d=np.einsum('nji,nj->ni',C,at(f'Cape_{r}_{c}')-N); rest=C[0].T@(at(f'Cape_{r}_{c}')[62]-N[62]); q=np.linalg.norm(d-rest,axis=1)*100; f=int(q[62:].argmax())+62
        o.setdefault(r,[]).append((round(q[f],0),f)); 
        if r<3: globals().setdefault('bad',{}).update({k:max(globals().get('bad',{}).get(k,0),round(float(q[k]))) for k in np.where(q>(16 if r==1 else 28))[0] if k>62})
for r in o: print('row',r,'furthest from its resting place on the back, cm (frame):',[(int(a),f) for a,f in o[r]])
up=np.array([[np.einsum('nji,nj->ni',C,at(f'Cape_{r}_{c}')-N)[:,2]*100 for c in range(7)] for r in(1,2,3)]).max((0,1)); print('cape above the neck by more than 12 cm:',[(int(f),int(up[f])) for f in np.where(up>12)[0] if f>62]); print('rows 1-2 torn off the back:',sorted(bad.items()) if 'bad' in globals() else [])

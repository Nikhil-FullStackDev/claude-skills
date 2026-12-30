"""How far palm direction asked for in handaim.py is reached, and the wrist angles. python anim/wristcheck.py R "range(205,214)" """
import sys,numpy as np; sys.path.insert(0,'anim')
z=np.load('anim/work/rig.npz'); B=[str(b) for b in z['bones']]; G=z['G'].astype(float); s=sys.argv[1]
import handpose as H; i='RL'.index(s); F=H.frame(s,z['rW'][i],z['rF'][i])
for f in eval(sys.argv[2]):
    M=G[f,B.index('hand'+s),:3,:3]@F; A=G[f,B.index('forearm'+s),:3,:3]@F; R=A.T@M; print(f,'fingers',M[:,0].round(2),'thumb side',M[:,1].round(2),'back of hand',M[:,2].round(2),'| wrist bend %.0f'%np.degrees(np.arccos(np.clip(R[0,0],-1,1))),'roll %.0f'%np.degrees(np.arctan2(R[2,1],R[1,1])))

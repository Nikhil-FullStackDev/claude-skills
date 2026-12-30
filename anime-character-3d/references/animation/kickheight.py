"""Does a kicking leg go up once and come down once? World height of ankle and toe tip per frame, rises after the top (and dips before it). python anim/kickheight.py [npz]"""
import sys,numpy as np
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); B=[str(b) for b in z['bones']]; H=z['heads'].astype(float); G=z['G'].astype(float)
def at(b,p=None): i=B.index(b); return 100*(np.einsum('nij,j->ni',G[:,i,:3,:3],H[i] if p is None else p)+G[:,i,:3,3])
RUN=[('R',200,215,'spinning roundhouse'),('L',185,199,'first kick'),('R',238,251,'jump kick 1'),('R',257,272,'jump kick 2')]
if __name__=='__main__':
    for s,a,b,n in RUN:
        h=H[B.index('foot'+s)]; A=at('foot'+s)[:,2]; T=at('foot'+s,h+np.array([0,-.17,-h[2]+.03]))[:,2]; Hp=at('thigh'+s)[:,2]; print(n,s)
        for nm,v in(('ankle',A),('toe  ',T),('ankle-hip',A-Hp),('toe-hip',T-Hp)):
            w=v[a:b+1]; t=int(w.argmax()); bad=[(a+i,round(float(w[i]-w[i-1]),1)) for i in range(1,len(w)) if (i<=t and w[i]<w[i-1]-.5) or (i>t and w[i]>w[i-1]+.5)]; print(' ',nm,w.round().astype(int).tolist(),'top',a+t,'wrong way:',bad)

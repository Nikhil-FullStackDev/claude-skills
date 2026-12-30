"""Limbs passing through each other or through the trunk, every frame, as rounded sticks between the joints. python anim/limbhit.py [rig.npz] [cm]"""
import sys,numpy as np
z=np.load(sys.argv[1] if len(sys.argv)>1 else 'anim/work/rig.npz'); TH=float(sys.argv[2]) if len(sys.argv)>2 else 1.5; B=[str(b) for b in z['bones']]; G=z['G'].astype(float); H=z['heads'].astype(float)
def P(n,o=None): i=B.index(n); h=H[i] if o is None else o; return np.einsum('fij,j->fi',G[:,i,:3,:3],h)+G[:,i,:3,3]
h=lambda n:H[B.index(n)]; S={}
for s in 'LR':
    S['uparm'+s]=(P('uparm'+s)*.75+P('forearm'+s)*.25,P('forearm'+s),.045); S['forearm'+s]=(P('forearm'+s),P('hand'+s),.036); m=[b for b in('fM1'+s,'fM1a'+s) if b in B]; e=h('hand'+s)+(h('hand'+s)-h('forearm'+s))*.30; S['hand'+s]=(P('hand'+s),P('hand'+s,e),.036)
    S['thigh'+s]=(P('thigh'+s)*.6+P('shin'+s)*.4,P('shin'+s),.068); S['shin'+s]=(P('shin'+s),P('foot'+s),.047); ft=h('foot'+s)+np.array([0,-.14,-.05]); S['foot'+s]=(P('foot'+s),P('foot'+s,ft),.042)
S['trunk']=(P('pelvis'),P('chest',h('chest')*.6+h('neck')*.4),.105); hd=h('head'); S['head']=(P('head',hd+np.array([0,-.02,.07])),P('head',hd+np.array([0,-.02,.13])),.085)
def dist(a,b,c,d):
    t=np.linspace(0,1,13); p=a[:,None]+(b-a)[:,None]*t[:,None]; q=c[:,None]+(d-c)[:,None]*t[:,None]; return np.linalg.norm(p[:,:,None]-q[:,None],axis=-1).min((1,2))
N=list(S); O=[]
for i,a in enumerate(N):
    for b in N[i+1:]:
        fa,fb=a[:-1] if a[-1] in 'LR' else a,b[:-1] if b[-1] in 'LR' else b
        if a[-1]==b[-1] and {fa,fb} in({'uparm','forearm'},{'forearm','hand'},{'thigh','shin'},{'shin','foot'},{'uparm','hand'},{'thigh','foot'}): continue
        if {fa,fb} in({'trunk','uparm'},{'trunk','thigh'},{'trunk','head'}) or (fa==fb=='thigh'): continue
        d=(S[a][2]+S[b][2]-dist(*S[a][:2],*S[b][:2]))*100; f=np.where(d>TH)[0]; f=f[f>=62]
        if len(f): O.append((d[f].max(),a,b,[(int(x),round(float(d[x]),1)) for x in f]))
for m,a,b,l in sorted(O,key=lambda v:-v[0]): print('HIT %s-%s worst %.1f cm, %d frames:'%(a,b,m,len(l)),l[:14])
print('frames with a limb through another:',len({f for o in O for f,_ in o[3]}))
# fingers: every finger joint against legs, trunk and the other arm
R_=[]
for s in 'LR':
    fb=[b for b in B if b[0]=='f' and b[1:2].isupper() and b.endswith(s)]
    if not fb: continue
    Q=np.stack([P(b) for b in fb],1)
    for k,(a,b,r) in S.items():
        if k in('hand'+s,'forearm'+s,'uparm'+s,'head'): continue
        d=b-a; t=np.clip(((Q-a[:,None])*d[:,None]).sum(-1)/(d*d).sum(-1)[:,None],0,1); m=(r+.006-np.linalg.norm(Q-a[:,None]-d[:,None]*t[...,None],axis=-1)).max(1)*100; f=np.where(m>.8)[0]; f=f[f>=62]
        if len(f): R_.append((m[f].max(),s,k,[(int(x),round(float(m[x]),1)) for x in f]))
for m,s,k,l in sorted(R_,key=lambda v:-v[0]): print('FINGERS',s,'in',k,'worst %.1f cm, %d frames'%(m,len(l)),l[:16])
print('frames with fingers inside something:',len({f for r in R_ for f,_ in r[3]}))

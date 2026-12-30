"""Clip | camera view | from his left | from above, as simple limbs. python anim/bodyview.py "FRAMES" out.png [cols] [npz]. Right side red, left side blue; no Blender needed."""
import sys,cv2,numpy as np; sys.path.insert(0,'anim')
F=eval(sys.argv[1]); C=int(sys.argv[3]) if len(sys.argv)>3 else 4; z=np.load(sys.argv[4] if len(sys.argv)>4 else 'anim/work/body.npz'); B=[str(b) for b in z['bones']]; H=z['heads'].astype(float); G=z['G'].astype(float); fo,go=z['f'],z['g']; dg=z['dg'] if 'dg' in z.files else np.zeros(len(G))
def at(b,p,f): i=B.index(b); return G[f,i,:3,:3]@p+G[f,i,:3,3]
h=lambda b:H[B.index(b)]; T=[]; S=260
for f in F:
    P={b:at(b,h(b),f) for b in B if b in('pelvis','spine','chest','neck','head') or b[-1] in 'RL' and b[:-1] in('uparm','forearm','hand','thigh','shin','foot')}; L=[('pelvis','spine',.12,(150,150,150)),('spine','chest',.12,(150,150,150)),('chest','neck',.09,(150,150,150)),('neck','head',.05,(170,200,230))]
    for s,c in(('R',(60,60,230)),('L',(230,140,40))):
        a=h('foot'+s); P['toe'+s]=at('foot'+s,a+np.array([0,-.16,-(a[2]-.02)]),f); P['heel'+s]=at('foot'+s,a+np.array([0,.05,-(a[2]-.02)]),f); e=h('hand'+s)-h('forearm'+s); P['fist'+s]=at('hand'+s,h('hand'+s)+e/np.linalg.norm(e)*.09,f)
        L+=[('chest','uparm'+s,.05,(120,120,120)),('uparm'+s,'forearm'+s,.05,c),('forearm'+s,'hand'+s,.04,c),('hand'+s,'fist'+s,.045,tuple(min(255,v+60) for v in c)),('pelvis','thigh'+s,.08,(120,120,120)),('thigh'+s,'shin'+s,.075,c),('shin'+s,'foot'+s,.05,c),('foot'+s,'heel'+s,.035,(0,200,255)),('heel'+s,'toe'+s,.032,(0,200,255))]
    a=cv2.imread(f'anim/work/fr/{f:03d}.png'); hz=go[f]-fo[f]*.55/3.5; q=P['pelvis']-[0,0,dg[f]]; k=fo[f]/(3.5+q[1]); cx,cy=384+k*q[0],hz-k*(q[2]-.55); w=1.9*k
    M=cv2.getAffineTransform(np.float32([[cx-w/2,cy-w/2],[cx+w/2,cy-w/2],[cx-w/2,cy+w/2]]),np.float32([[0,0],[S,0],[0,S]])); row=[cv2.warpAffine(a,M,(S,S),flags=cv2.INTER_AREA,borderValue=(40,40,40))]; cv2.putText(row[0],str(f),(5,24),0,.8,(0,255,0),2)
    p0=P['pelvis']; sc=S/1.9
    for nm,ax in(('cam',(0,2,1)),('left',(1,2,0)),('top',(0,1,2))):      # screen x, screen y, depth
        I=np.full((S,S,3),225,np.uint8); pr=lambda p:np.array([S/2+(p[ax[0]]-p0[ax[0]])*sc*(1 if nm!='left' else 1),S/2-(p[ax[1]]-p0[ax[1]])*sc])
        if nm!='top': y=int(S/2+p0[2]*sc); cv2.rectangle(I,(0,y),(S,S),(190,200,205),-1)
        near={'cam':lambda p:-p[1],'left':lambda p:p[0],'top':lambda p:p[2]}[nm]
        for u,v,rad,c in sorted(L,key=lambda e:near((P[e[0]]+P[e[1]])/2)):
            g=np.clip(1+.5*near((P[u]+P[v])/2-p0),.55,1.35); cv2.line(I,tuple(pr(P[u]).astype(int)),tuple(pr(P[v]).astype(int)),tuple(int(min(255,x*g)) for x in c),max(2,int(rad*1.5*sc)),cv2.LINE_AA)
        cv2.circle(I,tuple(pr(P['head']+(P['head']-P['neck'])*.6).astype(int)),int(.10*sc),(150,180,215),-1,cv2.LINE_AA); cv2.putText(I,nm,(5,S-6),0,.45,(0,0,0),1); row.append(I)
    T.append(np.hstack(row+[np.zeros((S,6,3),np.uint8)]))
while len(T)%C: T.append(T[0]*0)
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+C]) for i in range(0,len(T),C)]))

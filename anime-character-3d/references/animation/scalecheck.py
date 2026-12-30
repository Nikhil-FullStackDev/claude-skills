import sys,numpy as np,cv2; sys.path.insert(0,'anim'); from marks import load,J; from rest import R
z=np.load('anim/work/rig.npz'); f_=z['f']; M=load(); L=lambda a,b:np.linalg.norm(R[a]-R[b])
SEG=[('SR','ER'),('ER','FR'),('SL','EL'),('EL','FL'),('KR','AR'),('KL','AL')]; print({a+b:round(float(L(a,b)),3) for a,b in SEG},'P-N',round(float(L('P','N')),3),'thigh~',round(float(L('QR','KR')),3))
print('frame: solver px/m | px/m needed by: longest single segment, whole leg P-K-A, trunk')
o=[]
for k in sorted(M):
    p=M[k]['p']; d=lambda a,b:np.linalg.norm(p[J.index(a)]-p[J.index(b)]); s=[(d(a,b)/L(a,b),a+b) for a,b in SEG if d(a,b)==d(a,b)] or [(0,'-')]
    v=[(d('P','K'+x)+d('K'+x,'A'+x))/(L('Q'+x,'K'+x)+L('K'+x,'A'+x)) for x in 'RL']; leg=np.nanmax(v+[0]); o.append((k,f_[k]/3.5,max(s)[0],max(s)[1],leg,d('P','N')/L('P','N')))
for i,q in enumerate(o): print('%d: %.0f | %.0f %s, %.0f, %.0f'%q,end='   ' if i%3<2 else '\n')

# crown to chin of the drawn head in px, read from an enlarged grid; the model's head is .24 m
HEAD={66:56,90:57,118:63,128:65,143:63,150:70,165:65,174:68,183:63,188:58,192:56,196:54,208:54,212:57,215:62,222:60,235:60,237:59,243:51,246:48,259:43,261:46,264:42,267:41,275:50,279:55,283:58,288:61,293:67,300:67,304:65,312:66,340:66}
print('HEAD: frame solver->from head (too big %)'); print('  '.join('%d: %.0f->%.0f (%+.0f%%)'%(k,f_[k]/3.5,v/.24,(f_[k]/3.5/(v/.24)-1)*100) for k,v in HEAD.items()))

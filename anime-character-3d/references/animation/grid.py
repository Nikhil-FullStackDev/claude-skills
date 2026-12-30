import cv2,numpy as np,json
K=[78,84,88,92,96,100,104,110,126,140,143,145,147,149,151,153,155,157,159,161,163,165,167,169,171,174,179,182,184,186,188,190,191,192,194,196,198,200,202,204,206,208,209,211,213,215,217,219,221,223,225,227,229,231,233,235,237,239,241,243,245,247,249,251,253,256,258,260,262,264,266,268,270,272,274,276,278,280,282,284,286,288,290,292,294,296,298,300,304,308,312,316,320,326,340,360]
json.dump(K,open('anim/work/keys.json','w')); print(len(K))
for p in range(0,len(K),8):
    T=[]
    for i in K[p:p+8]:
        a=cv2.imread(f'anim/work/fr/{i:03d}.png'); a=cv2.convertScaleAbs(a,alpha=1.35,beta=22)[:,100:670]; a=cv2.resize(a,(600,539),interpolation=cv2.INTER_CUBIC); s=600/570
        for x in range(100,670,50): X=int((x-100)*s); cv2.line(a,(X,0),(X,539),(255,255,255) if x%100==0 else (170,170,170),1); cv2.putText(a,str(x),(X+1,10),0,.35,(0,255,255),1)
        for y in range(50,512,50): Y=int(y*s); cv2.line(a,(0,Y),(600,Y),(255,255,255) if y%100==0 else (170,170,170),1); cv2.putText(a,str(y),(1,Y-1),0,.35,(0,255,255),1)
        cv2.putText(a,f'#{i}',(520,30),0,.8,(0,255,0),2); T.append(a)
    while len(T)<8: T.append(T[0]*0)
    cv2.imwrite(f'anim/work/g{p//8:02d}.png',np.vstack([np.hstack(T[:4]),np.hstack(T[4:])]))

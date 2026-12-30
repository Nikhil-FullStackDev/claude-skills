"""Where the hips face while he spins into and out of the second jump kick (direction of his right side seen from above, deg; 0 = back to the camera, 90 = facing image left, 180 = facing the camera).
Read from the whole legs (turnsheet.py). The first fit let the hips lag the feet by two frames, which crossed the legs in the landing."""
import numpy as np
YAW={255:-3,256:22,257:55,258:93,259:124,260:152,261:188,262:235,266:283,267:300,268:330,269:378,270:423,271:449,272:462,273:470,274:476,275:480,276:481}
def apply(X,NM):
    a,b=NM.index('QR'),NM.index('QL'); K=sorted(YAW)
    for f in range(K[0],K[-1]+1):
        if 262<f<266: continue
        t=np.radians(np.interp(f,K,[YAW[k] for k in K])); m=(X[f,a]+X[f,b])/2; h=np.linalg.norm(X[f,a]-X[f,b])/2; z=np.clip((X[f,a]-X[f,b])[2]/2,-.35*h,.35*h); c=np.sqrt(h*h-z*z); d=np.array([c*np.cos(t),c*np.sin(t),z]); X[f,a],X[f,b]=m+d,m-d

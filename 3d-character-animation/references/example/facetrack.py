"""The face through the clip, read off enlarged eyes (first frame, expression). '' = the stern open-eyed face, narrow = brows down and eyes half shut in the strikes, calm = shut. No open mouth anywhere in the clip."""
TRACK=[(0,''),(145,'narrow'),(172,''),(182,'narrow'),(235,'calm'),(237,'narrow'),(242,''),(258,'narrow'),(263,'calm'),(264,'narrow'),(286,''),(291,'narrow'),(302,'')]
def narrow(src,dst,top=1341,brow=1480,lid=1672,left=470,right=1690,d=122):
    """Half-shut eyes out of the open face: brow and upper lid come down by d px, the lower lid and all below stay. Rows/columns are those of the 2208 x 2880 face picture."""
    import cv2,numpy as np
    a=cv2.imread(src); h,w=a.shape[:2]; y,x=np.mgrid[0:h,0:w].astype(np.float32); s=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)); wx=s((x-left+160)/160)*s((right+160-x)/160)
    # target row -> source row, piecewise straight: rows above top-260 and below the lower lid unchanged
    m=np.interp(np.arange(h),[0,top-260,top+d,brow+d,lid,h],[0,top-260,top,brow,lid,h]).astype(np.float32); cv2.imwrite(dst,cv2.remap(a,x,y+(m[:,None]-y)*wx,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE))
if __name__=='__main__':
    import sys; narrow(sys.argv[1],sys.argv[2])

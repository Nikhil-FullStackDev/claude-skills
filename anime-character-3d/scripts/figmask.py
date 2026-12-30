"""Shared figure/background separation."""
import numpy as np
from scipy import ndimage as nd
def background(a): return np.median(np.concatenate([a[:,:3].reshape(-1,3),a[:,-3:].reshape(-1,3)]),0)
def background_rows(a):
    """One background colour per row, so a page with a vertical gradient or vignette still separates cleanly."""
    e=np.median(np.concatenate([a[:,:3],a[:,-3:]],1),1); return nd.median_filter(e,(min(61,len(e)),1),mode='nearest')[:,None]
def figure(a,thr=24,bg=None):
    """True where the figure is. On a pale page, pixels only slightly off the background also count when an outline encloses them
    (white shirt on white paper). On a mid or dark page that rule would fill the gap between the legs, so it is off there."""
    pale=background(a).mean()>170; bg=background_rows(a) if bg is None else bg; d=np.linalg.norm(a-bg,axis=2); m=d>thr
    if not pale: return m
    l,n=nd.label(~m); edge=np.unique(np.concatenate([l[0],l[-1],l[:,0],l[:,-1]])); return m|((d>thr*.3)&~np.isin(l,edge))

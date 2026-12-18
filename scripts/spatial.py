"""Single-view, trial-local motion and segment features. No label input."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from pathlib import Path
def norm(x):return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x):return x/np.maximum(norm(x),1e-6)
def dot(x,y):return (x*y).sum(-1)
def angles(x,y):return np.degrees(np.arccos(dot(unit(x),unit(y)).clip(-1,1)))
def center(a):return (a[:,0]+a[:,1])/2
def stats(a,q=50):
    return np.array([np.percentile(c[np.isfinite(c)],q) if np.isfinite(c).any() else np.nan for c in a.T])
def local(a,sigma):
    mask=np.isfinite(a)
    den=gaussian_filter1d(mask.astype(float),sigma,axis=0,mode='nearest')
    return np.where(den>.1,gaussian_filter1d(np.where(mask,a,0),sigma,axis=0,mode='nearest')/np.maximum(den,.1),np.nan)
def features(tracks,side):
    n=len(tracks)
    # Both image orientations share a camera. Mirror pass is unflipped before extraction.
    v=tracks[:,:,[j^side for j in range(16)]].astype(float)
    parts=[];views=[]
    for a in (v[:,0],v[:,1]):
        pix=a[:,:,:3].copy();world=a[:,:,3:6].copy()
        # Fixed scale within the trial avoids enlarging limbs during a trunk bend.
        origin=center(pix[:,6:8]);scale=stats(norm(center(pix[:,:2])[:,:2]-origin[:,:2]),85)[0]
        pix=(pix-origin[:,None,:])/max(scale,1)
        h=[]
        for p in (pix,world):
            mid=center(p[:,6:8]);up=center(p[:,:2])-mid
            across=p[:,1]-p[:,0]
            forward=unit(np.cross(across,up))*(1-2*side)
            unitup=unit(up)
            arm=p[:,2]-p[:,0]
            # Signed projection and total elevation. Include projection magnitude.
            f=dot(arm,forward);b=dot(arm,-unitup)
            h.extend([np.degrees(np.arctan2(f,b)),np.hypot(f,b),angles(arm,-up)])
            for start in (0,6,1,7):
                a1=p[:,start+2]-p[:,start];a2=p[:,start+4]-p[:,start+2]
                h.extend([angles(a1,a2),angles(a1[:,:2],a2[:,:2])])
                for vec in (a1,a2,a1+a2):
                    h.extend([norm(vec[:,:2])[:,0],norm(vec)[:,0],vec[:,2]])
            for x in (up,across,p[:,7]-p[:,6],p[:,0]-mid,p[:,2]-mid,p[:,4]-mid,p[:,8]-mid,p[:,10]-mid,p[:,14]-mid):
                h.extend(x.T)
        views.append(np.column_stack(h))
        parts.append(a[:,:,6])
    pooled=local(np.ma.mean(np.ma.masked_invalid(np.stack(views)),axis=0).filled(np.nan),.8)
    parts.extend([pooled,views[0]-views[1]])
    # Temporal context always closes at trial boundaries.
    for step in (3,10):
        lo,hi=[pooled[np.clip(np.arange(n)+offset,0,n-1)] for offset in (-step,step)]
        parts.extend([hi-lo,(hi+lo)/2-pooled])
    return np.column_stack(parts).astype('f')

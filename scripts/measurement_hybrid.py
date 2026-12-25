"""Offline per-recording anatomical elbow candidates; no reference access.
Confidence is a landmark signal, not probability of correct angle.
"""
import numpy as np
from measurement_temporal_refiner import flexion

def personalized(world, confidence, ids, min_anchors=20):
    p=np.asarray(world,dtype=float);c=np.asarray(confidence,dtype=float)
    if p.ndim!=3 or p.shape[-1]!=3 or c.shape!=p.shape[:2]:
        raise ValueError("expected one recording, XYZ and scalar confidence")
    s,e,w=ids
    raw=flexion(p,ids)
    upper=p[:,e]-p[:,s];lower=p[:,w]-p[:,e]
    a=np.linalg.norm(upper,axis=-1);b=np.linalg.norm(lower,axis=-1)
    d=np.linalg.norm(p[:,w]-p[:,s],axis=-1)
    q=np.min(c[:,[s,e,w]],axis=1)
    valid=np.isfinite(raw)&np.isfinite(q)&(q>=.65)
    # Avoid near-straight/fully folded frames for length estimation; not a risk threshold.
    anchor=valid&(raw>=15)&(raw<=140)&(a>1e-8)&(b>1e-8)
    n=int(anchor.sum())
    endpoint=np.full_like(raw,np.nan);projected=endpoint.copy();weight=np.zeros_like(raw)
    if n<min_anchors:return raw,endpoint,projected,weight,n
    A,B=np.median(a[anchor]),np.median(b[anchor])
    if not (A>1e-8 and B>1e-8):return raw,endpoint,projected,weight,n
    # Trim unstable bone-length observations with a robust deviation bound.
    for x,m in ((a,A),(b,B)):
        mad=np.median(np.abs(x[anchor]-m))
        anchor&=np.abs(x-m)<=max(3*1.4826*mad,.10*m)
        if anchor.sum()<min_anchors:return raw,endpoint,projected,weight,int(anchor.sum())
    n=int(anchor.sum());A,B=np.median(a[anchor]),np.median(b[anchor])
    cos=(d*d-A*A-B*B)/(2*A*B)
    good=valid&np.isfinite(cos)&(np.abs(cos)<=1)
    endpoint[good]=np.degrees(np.arccos(cos[good]))
    # Parent-first projection: rescale the original upper segment, then
    # preserve the direction from the rescaled elbow to the observed wrist.
    rootdir=np.divide(upper,a[:,None],out=np.full_like(upper,np.nan),where=a[:,None]>1e-8)
    adjusted=p[:,s]+A*rootdir
    v=p[:,w]-adjusted;vn=np.linalg.norm(v,axis=1)
    pc=np.divide(np.sum(rootdir*v,axis=1),vn,out=np.full_like(raw,np.nan),where=vn>1e-8)
    projected[valid]=np.degrees(np.arccos(np.clip(pc[valid],-1,1)))
    # Do not use a correction with inconsistent independent geometric proxies.
    agree=good&np.isfinite(projected)&(np.abs(endpoint-projected)<=15)
    weight[agree]=.5*np.clip((q[agree]-.65)/.35,0,1)
    return raw,endpoint,projected,weight,n

def hybrid(backbone,raw,endpoint,projected,weight,mode):
    b,r,e,p,w=map(lambda x:np.asarray(x,dtype=float), (backbone,raw,endpoint,projected,weight))
    if not (b.shape==r.shape==e.shape==p.shape==w.shape):raise ValueError("unaligned estimates")
    use=np.isfinite(b)&(b>=0)&(b<=180)&np.isfinite(r)&np.isfinite(e)&np.isfinite(p)&np.isfinite(w)&(w>0)&(w<=.5)
    out=b.copy()
    consensus=(e+p)/2
    if mode=='blend':out[use]=(1-w[use])*b[use]+w[use]*consensus[use]
    elif mode=='residual':out[use]=np.clip(b[use]+w[use]*np.clip(consensus[use]-r[use],-20,20),0,180)
    else:raise ValueError('unknown hybrid mode')
    return out,use

"""Fixed temporal denoising for validation. Offline, not causal. No gap filling.
Hampel reads immutable input, then quadratic local Savitzky-Golay on each
finite contiguous recording segment. Native frame step must be explicit.
"""
import numpy as np

def segments(a,frames,step):
    if a.ndim!=1 or frames.ndim!=1 or len(a)!=len(frames) or step<=0 or not np.issubdtype(frames.dtype,np.integer) or np.any(np.diff(frames)<=0):
        raise ValueError('one ordered recording with unique integer native frame IDs required')
    start=0
    while start<len(a):
        if not np.isfinite(a[start]):start+=1;continue
        end=start+1
        while end<len(a) and np.isfinite(a[end]) and frames[end]-frames[end-1]==step:end+=1
        yield start,end
        start=end

def refine(a,frames,step=1,window=7,circular=False):
    a=np.asarray(a,dtype=float);frames=np.asarray(frames)
    if window<5 or window%2!=1:raise ValueError('odd window >=5 required')
    out=a.copy()
    for lo,hi in segments(a,frames,step):
        x=a[lo:hi].copy()
        if circular:x=np.degrees(np.unwrap(np.radians(x)))
        y=x.copy()
        for i in range(len(x)):
            sample=x[max(0,i-2):min(len(x),i+3)]
            if len(sample)<3:continue
            med=np.median(sample);mad=np.median(abs(sample-med));sigma=1.4826*mad
            # A genuinely constant local neighborhood indicates an isolated spike.
            if abs(x[i]-med)>max(2.8*sigma,1e-6):y[i]=med
        wl=min(window,len(y) if len(y)%2 else len(y)-1)
        if wl>=5:
            half=wl//2
            # local polynomial including end windows; exact on degree <=2
            for i in range(len(y)):
                start=max(0,min(i-half,len(y)-wl));pos=np.arange(start,start+wl)-i
                coef=np.linalg.lstsq(np.stack([np.ones(wl),pos,pos*pos],axis=1),y[start:start+wl],rcond=None)[0]
                out[lo+i]=coef[0]
        else:out[lo:hi]=y
        if circular:out[lo:hi]=(out[lo:hi]+180)%360-180
    return out

def flexion(p,ids):
    s,e,w=(p[:,i] for i in ids);a=e-s;b=w-e
    an=np.linalg.norm(a,axis=-1);bn=np.linalg.norm(b,axis=-1)
    cos=np.divide(np.sum(a*b,axis=-1),an*bn,out=np.full_like(an,np.nan,dtype=float),where=(an>1e-8)&(bn>1e-8))
    return np.degrees(np.arccos(np.clip(cos,-1,1)))

def parent_first_projection(world,conf,chains):
    """Experiment mirroring bundle parent-first rescaling with proper MP indices.
    Not inverse kinematics: no 2D reprojection, joint-axis, or depth objective.
    Never fills missing endpoints or estimates a length from low confidence."""
    p=np.asarray(world,dtype=float).copy();original=p.copy();confidence=np.asarray(conf)
    for chain in chains:
        for parent,child in zip(chain,chain[1:]):
            original_len=np.linalg.norm(original[:,child]-original[:,parent],axis=-1)
            high=np.all(np.isfinite(confidence[:,[parent,child],:])&(confidence[:,[parent,child],:]>=.65),axis=(1,2))
            ok=high&np.isfinite(original_len)&(original_len>1e-8)
            if not ok.any():continue
            length=np.median(original_len[ok]);v=p[:,child]-p[:,parent];n=np.linalg.norm(v,axis=-1)
            good=np.isfinite(n)&(n>1e-8)
            p[good,child]=p[good,parent]+v[good]*(length/n[good])[:,None]
    return p

def endpoint_flexion(world,conf,ids,low_only=True,min_anchor_frames=20):
    """Law-of-cosines candidate from shoulder/wrist distance and fixed median
    observed bone lengths. No inferred 3D elbow, no replacement of missing raw.
    Impossible triangles or unsupported endpoint/anchor confidence retain raw.
    This is a soft candidate with explicit provenance, not validated measurement.
    """
    p=np.asarray(world,dtype=float);c=np.min(np.asarray(conf),axis=-1)
    s,e,w=ids;raw=flexion(p,ids)
    a=np.linalg.norm(p[:,e]-p[:,s],axis=-1)
    b=np.linalg.norm(p[:,w]-p[:,e],axis=-1)
    d=np.linalg.norm(p[:,w]-p[:,s],axis=-1)
    anchors=np.all(np.isfinite(c[:,[s,e,w]])&(c[:,[s,e,w]]>=.65),axis=1)&np.isfinite(a)&np.isfinite(b)&(a>1e-8)&(b>1e-8)
    if anchors.sum()<min_anchor_frames:return raw,np.zeros(len(raw),dtype=bool),int(anchors.sum())
    A,B=np.median(a[anchors]),np.median(b[anchors])
    cos=(d*d-A*A-B*B)/(2*A*B)
    use=np.isfinite(raw)&np.isfinite(cos)&(abs(cos)<=1)&np.isfinite(c[:,s])&np.isfinite(c[:,w])&(c[:,s]>=.65)&(c[:,w]>=.65)
    if low_only:use&=np.isfinite(c[:,e])&(c[:,e]<.65)
    result=raw.copy();result[use]=np.degrees(np.arccos(cos[use]))
    return result,use,int(anchors.sum())

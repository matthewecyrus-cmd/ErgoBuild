"""Offline review cues for unfamiliar recordings, at 10 Hz. No label inputs."""
import numpy as np
from spatial import unit,angles,local,dot,norm
def estimate(a,b):
    if a.shape!=(len(a),50,3) or b.shape!=(len(a),2,16,7) or not len(a):
        raise ValueError('Require aligned tracks from one camera')
    p=np.ma.mean(np.ma.masked_invalid(b[:,:,:8,3:6].astype(float)),axis=1).filled(np.nan)
    p[:,:,2]*=-1
    out=np.full((len(p),3),np.nan)
    for side in (0,1):
        ids=[side,side+2,side+4]
        image=a[:,ids,:2].astype(float)
        arm=p[:,ids]
        valid=np.isfinite(image).all((1,2)) & np.isfinite(arm).all((1,2))
        u,w=np.diff(local(image,1),axis=1).transpose(1,0,2)
        f,g=np.diff(local(arm,1),axis=1).transpose(1,0,2)
        fractions=[]
        for seg in (u,w):
            length=norm(seg)[:,0]
            good=length[np.isfinite(length)&(length>1e-6)]
            if not len(good):break
            fractions.append(np.minimum(1,length/np.percentile(good,95)))
        if len(fractions)<2:continue
        for v in (u,w,f,g):valid&=norm(v)[:,0]>1e-6
        # Dampen the projected bend if either segment points toward the lens.
        projected=angles(u,w)*np.minimum(*fractions)
        depth=local(angles(f,g),3)
        out[valid,side]=(2*projected[valid]+depth[valid])/3
    s,o,e,oe,w,ow,l,r=p[:,[1,0,3,2,5,4,7,6]].transpose(1,0,2)
    down=unit(l+r-s-o)
    fw=-unit(np.cross(s-o,down))
    arm=unit(e-s)
    d=dot(arm,down);f=dot(arm,fw)
    # Filter the noisy depth component before atan2 so +/-180 cannot average to zero.
    sf=local(f,3)
    valid=(np.hypot(d,f)>=.15)&(np.hypot(d,sf)>=.15)&(norm(fw)[:,0]>.99)
    out[valid,2]=np.degrees(np.arctan2(sf[valid],d[valid]))
    return out

def visibility_warnings(b):
    """Per-frame flags for both passes of one view. Never remove benchmark cases."""
    if b.shape!=(len(b),2,16,7):raise ValueError('Incorrect landmark shape')
    visible=np.where(np.isfinite(b[:,:,:8,:7]).all(axis=-1),b[:,:,:8,6],0.)
    required={'leftElbow':[0,2,4],'rightElbow':[1,3,5],'rightUpper':[0,1,3,6,7]}
    # At least one pass must see every required point together.
    return {k:np.max(np.min(visible[:,:,js],axis=2),axis=1)<.5 for k,js in required.items()}

def motion_screen(a,b,learned,model):
    """Keep the existing learned path intact. Apply experimental cues only for review."""
    from arm_support import screen
    base=screen(a,b,learned,model)
    warnings=visibility_warnings(b)
    base['lowVisibility']=[ [k for k,flags in warnings.items() if flags[i]] for i in range(len(b))]
    if base['review']:
        estimates=estimate(a,b)
        base['angles']=[{k:float(q) for k,q in zip(('leftElbow','rightElbow','rightUpper'),row)
                         if k in old and np.isfinite(q)} for old,row in zip(learned,estimates)]
    return base

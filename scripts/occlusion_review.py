"""Offline 10 Hz single-view review. Never use reference data or another camera."""
import numpy as np
from arm_motion_review import estimate, motion_screen
from spatial import angles, dot, local, norm, unit


def bridge(values, suspect):
    """Require two reliable boundaries at most one second apart. Never cross missing values."""
    result = values.copy()
    anchors = np.flatnonzero(~suspect & np.isfinite(values))
    for i, j in zip(anchors, anchors[1:]):
        if 1 < j-i <= 10 and np.isfinite(values[i:j+1]).all():
            result[i+1:j] = np.linspace(values[i], values[j], j-i+1)[1:-1]
    return result


def overhead(a, grids):
    if grids.shape != (len(a), 90, 160) or grids.dtype != np.uint8:
        raise ValueError("Expected aligned packed 160x90 contrast at 10 Hz")
    x0, y0 = np.nanmedian(a[:,1,:2], axis=0)/8
    h = np.nanmedian(norm(a[:,1,:2]-a[:,7,:2]))/8
    if not np.isfinite([x0,y0,h]).all() or h <= 0:
        return np.zeros(len(a), bool)
    x = (np.arange(160)+.5-x0)/h
    y = (np.arange(90)+.5-y0)/h
    # For left-facing side views only. Compare overhead contrast with the torso region.
    roi = (x > -1.35) & (x < .55) & (abs(y[:,None]) < 1.4)
    energy = (((grids & 15) + .5*(grids >> 4))*roi).sum(2)
    fraction = energy[:,y < -.1].sum(1)/np.maximum(1,energy.sum(1))
    return local(fraction,1) > .1


def refine(a,b,baseline,grids=None):
    out = baseline.copy()
    a,b = a.astype(float),b.astype(float)
    hidden = np.max(np.nan_to_num(b[:,:,3,6]),1) < .5
    p = np.ma.mean(np.ma.masked_invalid(b[:,:,:8,3:6]),axis=1).filled(np.nan)
    u,w = np.diff(local(a[:,[1,3,5],:2],1),axis=1).transpose(1,0,2)
    f,g = np.diff(local(p[:,[1,3,5]],1),axis=1).transpose(1,0,2)
    projected = angles(u,w)
    depth = local(angles(f,g),3)
    suspect = hidden & (projected > 75) & (projected-depth > 45)
    # Recover the existing length-weighted projection. Keep the depth term unchanged.
    term = (3*out[:,1]-depth)/2
    repaired = bridge(term,suspect)
    use = suspect & np.isfinite(repaired) & (repaired != term)
    out[use,1] = (2*repaired[use]+depth[use])/3

    if grids is None:
        return out
    # Negative raw depth difference means left shoulder nearer the camera.
    if not np.nanmedian(p[:,0,2]-p[:,1,2]) < -.15:
        return out
    moving = overhead(a,grids)
    down = unit(local(a[:,6:8,:2].mean(1)-a[:,:2,:2].mean(1),2))
    hands = np.concatenate([a[:,[5,29,38],:2],b[:,:,5,:2]],axis=1)
    offset = local(hands,1)-local(a[:,1:2,:2],1)
    raised = (dot(offset,down[:,None]) < 0).any(1)
    eligible = hidden & moving & raised & (abs(out[:,2]) < 65)
    # Side-view approximation only. Project the actual shoulder-to-elbow
    # segment, never substitute the hand or the opposite arm for the elbow.
    forward = down[:,::-1]*[-1,1]
    for joints in (a[:,[1,3],:2],b[:,0,[1,3],:2],b[:,1,[1,3],:2]):
        arm = local(joints[:,1]-joints[:,0],1)
        pitch = np.degrees(np.arctan2(dot(arm,forward),dot(arm,down)))
        use = eligible & (abs(pitch) > abs(out[:,2])) & (norm(arm)[:,0]>1e-6)
        out[use,2] = pitch[use]
    return out


def occlusion_screen(a,b,learned,model,grids=None):
    result = motion_screen(a,b,learned,model)
    if result['review']:
        revised = refine(a,b,estimate(a,b),grids)
        for row, values in zip(result['angles'],revised):
            for k,v in zip(('leftElbow','rightElbow','rightUpper'),values):
                if k in row and np.isfinite(v):
                    row[k] = float(v)
    return result

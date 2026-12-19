"""Offline single-camera motion analysis at 10 Hz. No reference inputs."""
import numpy as np
from spatial import angles, dot, norm, unit, local
from arm_motion_review import estimate
from occlusion_review import refine, occlusion_screen


def wrap(x):
    return (x+180)%360-180


def reach_limit(bearing, observed, bend):
    """Planar approximation with equal projected segment lengths."""
    return wrap(bearing+np.clip(wrap(observed-bearing),-bend/2,bend/2))


def projection(points):
    s,e,w=points[:,:,[1,3,5]].transpose(2,0,1,3)
    u=e-s
    v=w-e
    def fraction(seg):
        lengths=norm(seg)[:,:,0]
        scale=np.nanpercentile(lengths,95,axis=0)
        return np.where(lengths>1e-6,np.minimum(1,lengths/np.maximum(scale,1e-6)),np.nan)
    return angles(u,v)*np.minimum(fraction(u),fraction(v))


def consensus(a,b,prior):
    result=prior.copy()
    a,b=a.astype(float),b.astype(float)
    points=np.concatenate((local(a[:,None,:8,:2],1),local(b[:,:,:8,:2],1)),axis=1)
    p=np.ma.mean(np.ma.masked_invalid(b[:,:,:8,3:6]),axis=1).filled(np.nan)
    side=np.nanmedian(p[:,0,2]-p[:,1,2])<-.15
    p[:,:,2]*=-1
    s,o,e,oe,w,ow,h,k=p[:,[1,0,3,2,5,4,7,6]].transpose(1,0,2)
    u,v=np.diff(local(p[:,[1,3,5]],1),axis=1).transpose(1,0,2)
    depth=local(angles(u,v),3)
    projected=projection(points)
    hidden=np.max(np.nan_to_num(b[:,:,3,6]),1)<.5
    if side:
        # Large apparent bends arise when a wrist doubles back over a hidden elbow.
        # Require two finite image tracks and limit the 3D contribution.
        enough=np.isfinite(projected).sum(1)>=2
        low=np.full(len(a),np.nan)
        low[enough]=np.nanpercentile(projected[enough],25,axis=1)
        weight=.5*np.minimum(1,25/np.maximum(depth,1))
        bend=low*(1-weight)+depth*weight
        use=hidden & enough & np.isfinite(bend+prior[:,1])
        result[use,1]=bend[use]
        shoulders,elbows,wrists=points[:,:,[1,3,5]].transpose(2,0,1,3)
        torso=points[:,:,6:8].mean(2)-points[:,:,:2].mean(2)
        down=unit(torso)
        forward=down[:,:,::-1]*[-1,1]
        arm=elbows-shoulders
        reach=wrists-shoulders
        height=dot(reach,down)/np.maximum(norm(torso)[:,:,0],1e-6)
        pick=np.arange(len(a)),np.argmin(np.nan_to_num(height,nan=np.inf),axis=1)
        def bearing(seg):
            return np.degrees(np.arctan2(dot(seg,forward),dot(seg,down)))[pick]
        pitch=reach_limit(bearing(reach),bearing(arm),result[:,1])
        # No imputation for missing frames or degenerate projected vectors.
        valid=(norm(reach)[pick][:,0]>.15*norm(torso)[pick][:,0]) & (norm(arm)[pick][:,0]>1e-6)
        use=valid & (height[pick]<.25) & (abs(prior[:,2])<80) & np.isfinite(pitch)
        result[use,2]=pitch[use]
    else:
        # Reduce reliance on depth where the two restored orientations disagree.
        xyz=local(b[:,:,[1,3,5],3:6],1)
        first,second=np.diff(xyz,axis=2).transpose(2,0,1,3)
        gap=abs(np.diff(angles(first,second),axis=1)[:,0])
        weight=.4/(1+(local(gap,3)/10)**2)
        bend=projected[:,0]*(1-weight)+depth*weight
        use=np.isfinite(prior[:,1]+bend) & ~hidden
        result[use,1]=bend[use]
        down=unit(h+k-s-o)
        forward=-unit(np.cross(s-o,down))
        arm=unit(e-s)
        f=local(dot(arm,forward),4)
        d=dot(arm,down)
        use=np.isfinite(prior[:,2]) & (np.hypot(f,d)>=.15)
        result[use,2]=np.degrees(np.arctan2(f[use],d[use]))
    return result


def consensus_screen(a,b,learned,model):
    r=occlusion_screen(a,b,learned,model)
    if r['review']:
        values=consensus(a,b,refine(a,b,estimate(a,b)))
        for row,vec in zip(r['angles'],values):
            for k,x in zip(('rightElbow','rightUpper'),vec[1:]):
                if k in row and np.isfinite(x):
                    row[k]=float(x)
    return r

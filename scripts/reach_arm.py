"""Local arm geometry and temporal context, independent per camera recording."""
import numpy as np
from spatial import norm,unit,angles,local,dot,stats


def describe(p):
    s,o,e,oe,w,ow,l,r=p.transpose(1,0,2)
    torso=(s+o-l-r)/2
    scale=np.maximum(.01,stats(norm(torso),90)[0])
    arm=e-s
    fore=w-e
    reach=w-s
    data=[]
    for v in [arm,fore,reach,torso,s-o,l-r,w-l,w-ow,e-oe]:
        length=norm(v)
        ratio=length/np.maximum(stats(length,95),.01)
        data.extend([unit(v),length/scale,ratio,np.sqrt(np.maximum(0,1-ratio**2))])
    for u,v in [(arm,fore),(arm,torso),(fore,torso),(reach,torso),(arm,s-o),(fore,s-o),(reach,s-o)]:
        data.extend([dot(unit(u),unit(v)),angles(u,v)])
    if p.shape[2]==3:
        lateral=unit(s-o-unit(torso)*dot(s-o,unit(torso))[:,None])
        forward=unit(np.cross(lateral,-unit(torso)))
        for v in [arm,fore,reach]:
            data.extend(dot(unit(v),axis) for axis in (lateral,-unit(torso),forward))
    return np.column_stack(data)


def features(a,b,side):
    order=[j^side for j in range(8)]
    sign=1-2*side
    q=local(a[:,order,:2].astype(float),.75)*[sign,1]
    m=np.ma.mean(np.ma.masked_invalid(b[:,:,order,:].astype(float)),axis=1).filled(np.nan)
    img=local(m[:,:,:2],.75)*[sign,1]
    spatial=local(m[:,:,3:6],.75)*[sign,1,-1]
    xy=describe(q)
    mp=describe(img)
    world=describe(spatial)
    hand=local(a[:,8+side*21:29+side*21,:2],.75)*[sign,1]
    palm=hand[:,[5,9,13,17]].mean(1)
    s,o,e,oe,w,ow,h,oh=q.transpose(1,0,2)
    scale=max(.01,stats(norm(s+o-h-oh),90)[0]/2)
    extras=[m[:,:,6],a[:,order,2],((img-q)/scale).reshape(len(a),-1)]
    for v in [palm-w,palm-e,hand[:,5]-hand[:,17],hand[:,4]-hand[:,9],palm-hand[:,0]]:
        extras.extend([unit(v),norm(v)/scale,angles(v,w-e),angles(v,e-s)])
    core=np.column_stack([xy,world,mp-xy,*extras])
    # Differences are computed entirely within one unbroken capture.
    return np.column_stack([core,local(core,2.5)-core,np.gradient(local(core,1.3),axis=0),
                            np.full(len(core),side)]).astype('f')

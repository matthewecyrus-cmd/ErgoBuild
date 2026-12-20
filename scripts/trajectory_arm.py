"""Offline arm trajectory experiment. All temporal statistics are per recording."""
from pathlib import Path
import numpy as np
from spatial import local, norm, unit, dot, angles
from broader_fit import records
from frozen_view_predict import SUBJECTS
from broader_review import direct
import compact_arm


def context(x):
    if len(x)<2 or not np.isfinite(x).all():
        raise ValueError('Expected a continuous finite trajectory')
    lo,mid,hi=np.percentile(x,[5,50,95],axis=0)
    centered=x-mid
    phase=centered/np.maximum(.05,hi-lo)
    blocks=[x,centered,phase]
    for width in (1,8):
        smoothed=local(x,width)
        blocks.extend([smoothed-x,np.gradient(smoothed,axis=0)*width])
    return np.column_stack(blocks)


def features(a,side):
    if side not in (0,1) or a.ndim!=3 or a.shape[1:]!=(50,3):
        raise ValueError('Expected one arm detector recording')
    p=local(a[:,:,:2].astype(float),.65)*[1-2*side,1]
    s,o,e,oe,w,ow,h,oh=p[:,[j^side for j in range(8)]].transpose(1,0,2)
    hand=p[:,8+21*side:29+21*side]
    palm=hand[:,[5,9,13,17]].mean(1)
    trunk=(s+o-h-oh)/2
    scale=np.percentile(norm(trunk),90)
    if not np.isfinite(scale) or scale<1:
        raise ValueError('Invalid scale')
    arm=e-s
    fore=w-e
    reach=w-s
    blocks=[]
    for v in (arm,fore,reach,palm-e,palm-w,palm-s,s-o,trunk,h-oh,w-h,ow-o,oe-o,w-ow,hand[:,5]-hand[:,17]):
        blocks.extend([v/scale,norm(v)/scale,unit(v)])
    for u,v in ((arm,fore),(arm,-trunk),(fore,-trunk),(arm,palm-e),(palm-w,fore),(reach,-trunk),(reach,s-o)):
        blocks.extend([angles(u,v)/180,dot(unit(u),unit(v))])
    return np.column_stack([context(np.column_stack(blocks)),np.full(len(a),side)]).astype('f')


def train():
    data=[]
    seen=set()
    for root,s,t,c,_ in records():
        name=f'{s}-{t}-{c}'
        if name in seen or s in SUBJECTS:
            raise ValueError(name)
        seen.add(name)
        with np.load(root/'arms'/(name+'.npz')) as z:
            a=z['tracks']
            np.testing.assert_array_equal(z['frames'],np.arange(len(a))*4)
        for side in (0,1):
            with np.load(f'reach-cache/{name}-{side}.npz') as z:
                y=z['y'][:,:2]
            if len(y)!=len(a):
                raise ValueError(name)
            data.append((s,features(a,side),y,side,[]))
    if len(seen)!=148:
        raise ValueError('Incomplete training data')
    compact_arm.train('trajectory',data)


def infer(a,nets):
    left,right=[direct(features(a,side),nets) for side in (0,1)]
    return np.column_stack((left[:,0],right))


if __name__=='__main__':
    train()

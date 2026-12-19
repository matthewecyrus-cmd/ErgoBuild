"""Bound learned arm corrections to recordings supported by COMFI video features."""
import json,numpy as np
from pathlib import Path
from scipy.spatial.distance import cdist
from segment import labels,angles,unit,norm,local
def signature(a,b):
    p=np.ma.mean(np.ma.masked_invalid(b[:,:,:8,3:6].astype(float)),axis=1).filled(np.nan)
    p[:,:,2]*=-1
    chunks=[]
    for side in (0,1):
        v=a[:,[side,side+2,side+4],:2].astype(float)
        d=angles(v[:,1]-v[:,0],v[:,2]-v[:,1])
        y=labels(p,side)
        u=p[:,side+2]-p[:,side]
        w=p[:,side+4]-p[:,side+2]
        chunks.append(np.column_stack([d,y[:,0],y[:,11],unit(u),unit(w)]))
    z=np.column_stack(chunks)
    return np.nanpercentile(z,[10,50,90],axis=0).ravel()
def fit():
    xs=[];owners=[]
    for file in sorted(Path('arms').glob('*.npz')):
        a=np.load(file)['tracks'];b=np.load(Path('tracks')/file.name)['tracks']
        xs.append(signature(a,b));owners.append(file.stem.split('-')[0])
    assert len(xs)==96 and len(set(owners))==16
    x=np.array(xs);assert np.isfinite(x).all()
    scale=np.std(x,axis=0).clip(.001)
    d=cdist(x/scale,x/scale)
    d[np.equal.outer(owners,owners)]=np.inf
    cutoff=np.percentile(d.min(1),95)
    return x,scale,cutoff
def distance(sig,model):
    x,scale,cutoff=model
    if not np.isfinite(sig).all():return np.inf
    return np.min(np.linalg.norm((x-sig)/scale,axis=1))/cutoff
if __name__=='__main__':
    model=fit()
    np.savez('arm-support.npz',x=model[0],scale=model[1],cutoff=model[2])
    for folder in ('independent','research'):
        for f in sorted(Path(folder,'arms' if folder=='independent' else '').glob('*.npz')):
            data=np.load(f)
            a,b=(data['a'],data['b']) if folder=='research' else (data['tracks'],np.load(Path('independent/tracks')/f.name)['tracks'])
            print(f.stem,round(distance(signature(a,b),model),3))

def review_estimates(a,b):
    # Approximate cues only. Sagittal direction is undefined near pure abduction.
    p=np.ma.mean(np.ma.masked_invalid(b[:,:,:8,3:6].astype(float)),axis=1).filled(np.nan)
    p[:,:,2]*=-1
    values=[]
    for side in (0,1):
        v=local(a[:,[side,side+2,side+4],:2].astype(float),.7)
        u=v[:,1]-v[:,0];w=v[:,2]-v[:,1]
        d=angles(u,w)
        raw=labels(p,side)
        # Prefer projected angle when both segments remain close to maximal length.
        weights=[]
        for vec in (u,w):
            length=norm(vec)[:,0]
            weights.append(np.clip((length/np.maximum(1,np.nanpercentile(length,95))-.65)/.25,0,1))
        confidence=np.minimum(*weights)
        values.append(confidence*d+(1-confidence)*raw[:,0])
    values.append(raw[:,1])
    return np.column_stack(values)
def screen(a,b,learned,model):
    if len(learned)!=len(a) or len(b)!=len(a) or not len(a):raise ValueError('unaligned or empty recording')
    score=distance(signature(a,b),model)
    if score<=1:return dict(review=False,ratio=score,angles=learned,automatic=learned)
    review=review_estimates(a,b)
    targets=('leftElbow','rightElbow','rightUpper')
    cues=[{k:float(q) for k,q in zip(targets,y) if np.isfinite(q) and k in old} for y,old in zip(review,learned)]
    return dict(review=True,ratio=score if np.isfinite(score) else None,angles=cues,automatic=[{} for _ in learned])

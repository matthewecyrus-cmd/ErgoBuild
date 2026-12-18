"""Arm-specific residual estimation with bilateral motion and limb orientation."""
from pathlib import Path
import numpy as np,runpy,json,itertools
from spatial import angles,norm,unit,local,stats,dot
from scipy.ndimage import gaussian_filter1d
s=runpy.run_path(str(Path(__file__).with_name('spatial-fit.py')))
api=s['api'];keys=s['keys']
def arm_features(t,side):
    v=t[:,:,[j^side for j in range(16)]].astype(float)
    signals=[]
    for raw in (v[:,0],v[:,1]):
        row=[]
        for sl in (slice(0,3),slice(3,6)):
            p=raw[:,:,sl]
            up=unit((p[:,0]+p[:,1]-p[:,6]-p[:,7])/2)
            fwd=unit(np.cross(p[:,1]-p[:,0],up))*(1-2*side)
            right=unit(np.cross(up,fwd))
            scale=stats(norm(p[:,0]-p[:,6]),75)[0]
            u=p[:,2]-p[:,0];l=p[:,4]-p[:,2];reach=p[:,4]-p[:,0]
            row.extend([angles(u,l),angles(u,-up),angles(l,-up),angles(u[:,:2],l[:,:2]),angles(reach,-up)])
            for d in (u,l,reach,p[:,4]-p[:,6],p[:,4]-p[:,5],p[:,2]-p[:,3],p[:,4]-p[:,1],p[:,2]-p[:,6]):
                q=unit(d)
                row.extend([dot(q,up),dot(q,fwd),dot(q,right),norm(d)[:,0]/scale,norm(d[:,:2])[:,0]/scale])
            row.extend([dot(unit(np.cross(u,l)),axis) for axis in (up,right,fwd)])
        signals.append(np.column_stack(row))
    geom=local(np.ma.mean(np.ma.masked_invalid(signals),axis=0).filled(np.nan),.7)
    ctx=[geom,signals[0]-signals[1]]
    for h in (2,6,14):
        l,r=[geom[np.clip(np.arange(len(t))+k,0,len(t)-1)] for k in (-h,h)]
        ctx.extend([r-l,(l+r)/2-geom])
    return np.column_stack(ctx)
def dataset():
    for sub,side,path in json.load(open('features/index.json')):
        name=Path(path).stem.rsplit('-',1)[0]
        geo=arm_features(np.load('tracks/'+name+'.npz')['tracks'],side)
        data=np.load(path)
        x=data['x']
        a=np.column_stack([x[:,:180],x[:,920:],geo]).astype('f')
        # Angular anchor independent of reference and fitted models.
        anchor=x[:,[920,924]].copy()
        for j,col in enumerate([0,4]):
            fallback=np.ma.median(np.ma.masked_invalid(x[:,920+col:1010:10]),axis=1).filled(np.nan)
            anchor[:,j]=np.where(np.isfinite(anchor[:,j]),anchor[:,j],np.nan_to_num(fallback,nan=60 if j==0 else 20))
        yield sub,side,a,anchor,data['labels'][:,[0,4]],data['ids']
def train(d,tag):
    held=api['second'] if tag=='forward' else api['test']
    tr=[r for r in d if r[0] not in held]
    x=np.vstack([r[2] for r in tr])
    y=np.vstack([r[4]-r[3] for r in tr])
    x[:,~np.isfinite(x).any(0)]=0
    mu=np.nanmean(x,0);sd=np.maximum(.005,np.nanstd(x,0))
    x=np.clip(np.nan_to_num((x-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    models=[]
    for i in (38,39):
        w=fit(x,(y-center)/scale,i)
        models.append(w)
        np.savez(f'arm-{tag}-{i}.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{k}':p for k,p in enumerate(w)})
    out={}
    for sub,side,a,anchor,_,ids in d:
        if sub not in held:continue
        z=np.clip(np.nan_to_num((a-mu)/sd),-4,4)
        pred=np.mean([api['original']['forward'](z,w) for w in models],axis=0)*scale+center
        result=gaussian_filter1d(anchor+pred,.9,axis=0,mode='nearest')
        for i,vals in zip(ids,result):
            out.setdefault(i,{}).update({keys[k+side]:float(v) for k,v in zip([0,4],vals)})
    return out
def fit(x,y,seed):
    rng=np.random.default_rng(seed)
    size=[x.shape[1],160,80,2]
    p=[]
    for a,b in zip(size,size[1:]):
        p.extend([(rng.normal(size=(a,b))*(1.5/a)**.5).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(q) for q in p];v=[q.copy() for q in m]
    t=0
    for epoch in range(24):
        lr=.0015*(1+np.cos(epoch*np.pi/24))/2+.00008
        for ids in np.array_split(rng.permutation(len(x)),90):
            t+=1
            a=x[ids]
            b=np.maximum(a@p[0]+p[1],0)
            c=np.maximum(b@p[2]+p[3],0)
            e=np.nan_to_num(c@p[4]+p[5]-y[ids])
            h=e/np.sqrt(.025+e*e)/len(ids)
            j=(h@p[4].T)*(c>0)
            k=(j@p[2].T)*(b>0)
            grads=[a.T@k,k.sum(0),b.T@j,j.sum(0),c.T@h,h.sum(0)]
            for i,g in enumerate(grads):
                m[i]*=.9;m[i]+=.1*g
                v[i]*=.999;v[i]+=.001*g*g
                p[i]-=lr*(m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-7)+.01*p[i])
    return p
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    d=list(dataset())
    with ThreadPoolExecutor(2) as pool:
        a,b=pool.map(lambda tag:train(d,tag),['forward','reverse'])
    json.dump({**a,**b},open('arm.json','w'),allow_nan=False)

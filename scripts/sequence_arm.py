"""Three-arm-channel experiment. Time offsets are clipped to the current trial."""
from limb import features,labels
from segment import *
def rep(a,b,side):
    x=features(a,b,side)
    g=geom(a,b,side)
    p=b[:,:,[j^side for j in range(16)],:]
    m=np.ma.mean(np.ma.masked_invalid(p.astype(float)),axis=1).filled(np.nan)
    v=m[:,:,:2]
    scale=max(stats(norm(v[:,:2].mean(1)-v[:,10:12].mean(1)),90)[0],1)
    hip=v[:,6:8].mean(1)
    sign=1-2*side
    q=a[:,[j^side for j in range(8)],:2]
    h=a[:,8+21*side:29+21*side,:2]
    # Correct off-center viewing direction using normalized image coordinates.
    channels=[x[:,:(x.shape[1]-1)//3],g[:,:14],g[:,80:128],((hip-[640,360])*[sign,1])/scale]
    for r in [q,v[:,:8],m[:,:8,3:6]]:
        s,o,e,oe,w,ow,l,r=r.transpose(1,0,2)
        for d in (e-s,w-e,w-s,s-o,oe-o,ow-oe,ow-o,s+o-l-r):
            length=norm(d)
            channels.extend([length/np.maximum(.005,stats(length,98)),unit(d)])
        channels.extend([angles(e-s,w-e),angles(e-s,l+r-s-o),angles(w-e,l+r-s-o)])
    return local(np.column_stack(channels),.52).astype('f')
def dataset(root='.',train=True):
    for path in sorted((Path(root)/'arms').glob('*.npz')):
        a=np.load(path);b=np.load(Path(root)/'tracks'/path.name)
        assert np.array_equal(a['frames'],b['frames']) and np.all(np.diff(a['frames'])==4)
        name=path.stem
        if train:p=np.load('geometry/'+name.rsplit('-',1)[0]+'.npz')['points']
        for side in (0,1):
            x=rep(a['tracks'],b['tracks'],side)
            y=labels(p,side) if train else None
            yield name.split('-')[0],x,y,side,[name+'-'+str(i) for i in a['frames']]
def context(n):
    return np.clip(np.arange(n)[:,None]+[-5,-2,0,2,5],0,n-1)
def forward(x,ix,p,rng=None):
    a=np.maximum(x@p[0]+p[1],0)
    mask=1 if rng is None else (rng.random(a.shape,dtype='f')>.12).astype('f')/.88
    a*=mask
    b=a[ix].reshape(len(ix),-1)
    c=np.maximum(b@p[2]+p[3],0)
    d=np.maximum(c@p[4]+p[5],0)
    return d@p[6]+p[7],(a,b,c,d,mask)
def fit(x,y,ix,seed):
    rng=np.random.default_rng(seed)
    p=[]
    for a,b in [(x.shape[1],96),(480,128),(128,80),(80,y.shape[1])]:
        p.extend([(rng.normal(size=(a,b))*(1.7/a)**.5).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(q) for q in p];v=[q.copy() for q in m]
    t=0
    for epoch in range(40):
        lr=.0018*(1+np.cos(epoch*np.pi/40))/2+.00005
        # Training uses contiguous blocks to share the local encoder.
        chunks=np.arange(0,len(x),64)
        for starts in np.array_split(rng.permutation(chunks),115):
            ids=(starts[:,None]+np.arange(64)).flatten()
            ids=ids[ids<len(x)]
            t+=1
            src,ind=np.unique(ix[ids].ravel(),return_inverse=True)
            ind=ind.reshape(-1,5)
            inp=x[src]
            pred,(a,b,c,d,mask)=forward(inp,ind,p,rng)
            e=np.nan_to_num(pred-y[ids])
            h=e/np.sqrt(.01+e*e)/len(ids)
            h[:,:2]*=6;h[:,2:]*=2.5
            j=(h@p[6].T)*(d>0)
            k=(j@p[4].T)*(c>0)
            u=(k@p[2].T).reshape(len(ids),5,-1)
            da=np.zeros_like(a)
            for l in range(5):
                # Clipped boundaries may map several samples to one row.
                np.add.at(da,ind[:,l],u[:,l])
            da*=mask*(a>0)
            grads=[inp.T@da,da.sum(0),b.T@k,k.sum(0),c.T@j,j.sum(0),d.T@h,h.sum(0)]
            for i,g in enumerate(grads):
                m[i]*=.9;m[i]+=.1*g
                v[i]*=.999;v[i]+=.001*g*g
                p[i]-=lr*(m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-7)+.01*p[i])
    return p
def train(data,tag,seed):
    held=api['second'] if tag=='forward' else api['test'] if tag=='reverse' else {tag}
    tr=[row for row in data if row[0] not in held]
    assert not held.intersection(r[0] for r in tr)
    a=np.vstack([r[1] for r in tr]);y=np.vstack([r[2] for r in tr])
    indices=[];off=0
    for r in tr:
        indices.append(context(len(r[1]))+off);off+=len(r[1])
    mu=np.nanmean(a,0);sd=np.maximum(.005,np.nanstd(a,0))
    x=np.clip(np.nan_to_num((a-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    w=fit(x,(y-center)/scale,np.vstack(indices),seed)
    np.savez(f'seqarm-{tag}-{seed}.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{i}':q for i,q in enumerate(w)})
    print(tag,seed,len(x),flush=True)
if __name__=='__main__':
    import sys
    data=list(dataset())
    with ThreadPoolExecutor(4) as pool:list(pool.map(lambda t:train(data,*t),[(tag,i) for tag in sys.argv[1:] for i in (78,79)]))

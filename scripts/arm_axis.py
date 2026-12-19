"""Camera-local torso and arm kinematics for single-camera angle estimation."""
from segment import *
import sys
def make(a,b,side):
    mp=b[:,:,[j^side for j in range(16)]]
    m=np.ma.mean(np.ma.masked_invalid(mp.astype(float)),1).filled(np.nan)
    h=a[:,8+side*21:29+side*21,:2]
    q=a[:,[j^side for j in range(8)],:2].astype(float)
    z=[]
    for p in (q,m[:,:8,:2]):
        s,o,e,oe,w,ow,l,r=p.transpose(1,0,2)
        down=unit(l+r-s-o)
        lat=down[:,::-1]*[1-2*side,2*side-1]
        width=stats(norm(s-o),92)[0]
        kn=h[:,[5,9,13,17]].mean(1)
        scale=max(stats(norm((s+o-l-r)/2),90)[0],1)
        vec=[e-s,w-e,w-s,s-o,l-r,oe-o,ow-oe,ow-o,e-oe,w-ow,e-l,w-l,s-l,e-o,w-o,kn-e,kn-w,h[:,5]-h[:,17]]
        for v in vec:
            length=norm(v)
            z.extend([dot(v,lat)/scale,dot(v,down)/scale,length/scale,length/np.maximum(1,stats(length,95))])
        for d in (w-e,w-s,oe-o,s-o,l-r,kn-e,down):
            z.append(angles(e-s,d))
        z.extend([down[:,0]*(1-2*side),down[:,1],norm(s-o)/max(width,1)])
    for p in [m[:,:,:3],m[:,:,3:6]]:
        s,o,e,oe,w,ow,l,r=p[:,:8].transpose(1,0,2)
        for up in (unit(s+o-l-r),unit(s-l)):
            axis=unit(np.cross(s-o,up))*(2*side-1)
            across=unit(np.cross(up,axis))
            for d in (e-s,w-e,w-s,oe-o,ow-oe,l-r):
                v=unit(d)
                z.extend([dot(v,-up),dot(v,axis),dot(v,across)])
            z.extend([angles(e-s,-up),angles(e-s,w-e)])
    z.extend([a[:,[side,side+2,side+4,side+6],2],m[:,:8,6]])
    mat=local(np.column_stack(z),.7)
    return np.column_stack([mat,local(mat,2.5)-mat,np.gradient(local(mat,1.25),axis=0),np.full(len(a),side)]).astype('f')
def dataset(root='.',train=True):
    for path in sorted((Path(root)/'arms').glob('*.npz')):
        a=np.load(path);b=np.load(Path(root)/'tracks'/path.name)
        assert np.array_equal(a['frames'],b['frames']) and np.all(np.diff(a['frames'])==4)
        name=path.stem
        if train:p=np.load('geometry/'+name.rsplit('-',1)[0]+'.npz')['points']
        for side in (0,1):
            x=make(a['tracks'],b['tracks'],side)
            y=labels(p,side)[:,:2] if train else None
            yield name.split('-')[0],x,y,side,[name+'-'+str(i) for i in a['frames']]
def fit(x,y,seed):
    rng=np.random.default_rng(seed)
    size=[x.shape[1],160,96,2]
    p=[]
    for a,b in zip(size,size[1:]):
        p.extend([(rng.normal(size=(a,b))*(1.5/a)**.5).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(q) for q in p];v=[q.copy() for q in m]
    t=0
    for epoch in range(28):
        lr=.0015*(1+np.cos(epoch*np.pi/28))/2+.00008
        for ids in np.array_split(rng.permutation(len(x)),110):
            t+=1
            a=x[ids]
            b=np.maximum(a@p[0]+p[1],0)
            mask=(rng.random(b.shape,dtype='f')>.1).astype('f')/.9
            b*=mask
            c=np.maximum(b@p[2]+p[3],0)
            e=np.nan_to_num(c@p[4]+p[5]-y[ids])
            h=e/np.sqrt(.012+e*e)/len(ids)
            j=(h@p[4].T)*(c>0)
            k=(j@p[2].T)*(b>0)*mask
            grads=[a.T@k,k.sum(0),b.T@j,j.sum(0),c.T@h,h.sum(0)]
            for i,g in enumerate(grads):
                m[i]*=.9;m[i]+=.1*g
                v[i]*=.999;v[i]+=.001*g*g
                p[i]-=lr*(m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-7)+.01*p[i])
    return p
def train(tag,data):
    held=api['second'] if tag=='forward' else api['test'] if tag=='reverse' else {tag}
    tr=[row for row in data if row[0] not in held]
    assert not held.intersection(r[0] for r in tr)
    a=np.vstack([r[1] for r in tr]);y=np.vstack([r[2] for r in tr])
    mu=np.nanmean(a,0);sd=np.maximum(.005,np.nanstd(a,0))
    x=np.clip(np.nan_to_num((a-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    def run(seed):
        w=fit(x,(y-center)/scale,seed)
        np.savez(f'axis-{tag}-{seed}.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{i}':q for i,q in enumerate(w)})
        print(tag,seed,len(x),flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,[93,94]))
def replay(root='.',mode='loo'):
    result={};nets={}
    for sub,x,_,side,ids in dataset(root,False):
        if mode=='all':
            assert sub in ('4801','4827')
            tag=mode
        else:
            if sub not in api['test']|api['second']:continue
            tag=sub
        if tag not in nets:nets[tag]=[dict(np.load(f'axis-{tag}-{s}.npz')) for s in [93,94]]
        preds=[]
        for p in nets[tag]:
            z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
            preds.append(api['original']['forward'](z,[p[f'w{i}'] for i in range(6)])*p['scale']+p['center'])
        y=gaussian_filter1d(np.mean(preds,0),.55,axis=0,mode='nearest')
        for i,v in zip(ids,y):
            row=result.setdefault(i,{})
            row[keys[side]]=[float(v[0])]
            if side:row[keys[5]]=[float(v[1])]
    if mode!='all':assert len(result)==21042
    Path('axis-'+mode+'.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    data=list(dataset())
    if sys.argv[1]=='all':
        train('all',data)
        replay('independent','all')
    else:
        with ThreadPoolExecutor(2) as pool:list(pool.map(lambda tag:train(tag,data),sorted(api['test']|api['second'])))
        replay()

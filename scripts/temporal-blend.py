"""Offline single-view temporal network. Run with the 8 RTMW3D-temporal-*.zip and 4 fresh-temporal-*.zip archives."""
import numpy as np, json, zipfile, glob, itertools
from pathlib import Path
keys='leftElbow rightElbow leftKnee rightKnee leftUpper rightUpper leftElevation rightElevation trunkPitch trunkSide'.split()
sources='motion_learned_smooth video_raw full_base full_planar full_hybrid motion_raw_rtm learned_anchor heavy_base rtmw3d_posecrop_pinhole'.split()
train=set('1012 1118 1508 1602 1847 2112 2198 2307'.split())
test=set('3361 4162 4216 4279'.split())
def features(rr):
    n=len(rr)
    assert all(b['frame']==a['frame']+4 for a,b in zip(rr,rr[1:]))
    v=np.array([[[r['candidates'].get(s,{}).get(k) for k in keys] for s in sources] for r in rr],float)
    t=np.arange(n)
    valid=np.isfinite(v)
    support=valid[:,[0,1,2,4,5,6,7,8]].any(1)
    left=np.maximum.accumulate(np.where(support,t[:,None],-100))
    right=np.minimum.accumulate(np.where(support,t[:,None],n+100)[::-1])[::-1]
    ok=(t[:,None]-left<=10)&(right-t[:,None]<=10)
    for a in v.reshape(n,-1).T:
        ix=np.flatnonzero(np.isfinite(a))
        if len(ix):
            fill=np.interp(t,ix,a[ix])
            a[:]=np.where(np.interp(t,ix,ix,left=-100,right=n+100)==t,fill,np.nan)
            for l,h in zip(ix,ix[1:]):
                if h-l>20:a[l+1:h]=np.nan
    w=v.reshape(n,-1)
    X=[w,valid[:,:6].reshape(n,-1)]
    for step in [2,5,10,20]:
        before,after=[w[np.clip(t+i,0,n-1),:40] for i in (-step,step)]
        X.extend([(before+after)/2,after-before])
    X.extend([np.broadcast_to(np.ma.median(np.ma.masked_invalid(w[:,:40]),axis=0).filled(np.nan),(n,40))])
    return np.hstack(X).astype('f'),ok
def data():
    records=[]
    for file in sorted(glob.glob('RTMW3D-temporal-*.zip')+glob.glob('fresh-temporal-*.zip')):
        with zipfile.ZipFile(file) as z:
            rr=json.loads(z.read('temporal-predictions.json'))['rows']
            assert all('expected' not in r for r in rr)
            for group,rows in itertools.groupby(rr,lambda r:(r['subject'],r['task'],r['camera'])):
                rows=list(rows)
                x,m=features(rows)
                records.append((group,x,m,file,[r['id'] for r in rows]))
    assert len(set(r[0] for r in records))==len(records)==72
    return records
def labels(records):
    refs={}
    for file in set(r[3] for r in records):
        with zipfile.ZipFile(file) as z: refs[file]=json.loads(z.read('temporal-reference.json'))
    return np.array([[refs[file][i].get(k) for k in keys] for _,_,_,file,ids in records for i in ids],dtype='f')
def fit(x,y,seed):
    rng=np.random.default_rng(seed)
    size=[x.shape[1],192,96,10]
    p=[]
    for a,b in zip(size,size[1:]):
        p.extend([(rng.normal(size=(a,b))*(1.5/a)**.5).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(q) for q in p];v=[q.copy() for q in m]
    t=0
    for epoch in range(36):
        lr=.0015*(1+np.cos(epoch*np.pi/36))/2+.00008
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
def forward(x,p):
    return np.maximum(np.maximum(x@p[0]+p[1],0)@p[2]+p[3],0)@p[4]+p[5]
def run(d,tr,te):
    assert not tr&te
    a,b=([r for r in d if r[0][0] in group] for group in (tr,te))
    x,z=[np.vstack([r[1] for r in group]) for group in (a,b)]
    y=labels(a)
    x[:,~np.isfinite(x).any(0)]=0
    mu=np.nanmean(x,0);sd=np.maximum(.2,np.nanstd(x,0))
    x,z=[np.clip(np.nan_to_num((q-mu)/sd),-4,4) for q in (x,z)]
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    ps=[]
    weights=dict(mu=mu,sd=sd,center=center,scale=scale)
    for i in range(3):
        p=fit(x,(y-center)/scale,i+32)
        weights.update({f"seed{i}_{j}":v for j,v in enumerate(p)})
        ps.append(forward(z,p)*scale+center)
    np.savez_compressed("temporal-weights.npz",**weights)
    pred=np.mean(ps,0)
    start=0
    for _,xx,mask,_,_ in b:
        q=pred[start:start+len(xx)]
        q[:]=np.array([np.convolve(np.pad(col,2,mode='edge'),[.08,.24,.36,.24,.08],'valid') for col in q.T]).T
        q[~mask]=np.nan
        start+=len(xx)
    pred[:,[0,1,2,3,6,7]]=np.clip(pred[:,[0,1,2,3,6,7]],0,180)
    actual=labels(b)
    err=np.abs(pred-actual)
    print(sorted(te),len(err),np.nanmean(err,0).round(2),np.nanmean(err),np.nanpercentile(err,90,axis=0).round(2),flush=True)
    return pred,actual,b

if __name__=='__main__':
    import joblib,runpy,hashlib
    HERE=Path(__file__).resolve().parent
    assert hashlib.sha256(Path('eight/models.joblib').read_bytes()).hexdigest()=='25061788a7264386f7c20344d6e2fd0dc2e7229fd6d699e5d96f54e2a2319549'
    net,_,testing=run(data(),train,test)
    m=joblib.load('eight/models.joblib')
    print(m.keys())
    f=runpy.run_path(str(HERE/'frozen-sequence-validation.py'))
    opts=json.load(open('eight/freeze.json'))['choices']
    rr=[];ref={}
    for file in sorted(glob.glob('fresh-temporal-*.zip')):
     with zipfile.ZipFile(file) as z:
        rr.extend(json.loads(z.read('temporal-predictions.json'))['rows'])
        ref.update(json.loads(z.read('temporal-reference.json')))
    pr={}
    for k,reg in m.items():
     f['merge'](pr,f['predict'](f['examples'](rr,k,opts[k]),k,reg))
     print(k,flush=True)
    d=json.load(open('verified-accuracy-evidence.json'))['methods']['expanded_eight_train']
    for r in rr:r['expected']=ref[r['id']]
    for k in m:
     assert f['m'].metrics(rr,pr,k)==d['overall'][k]
    json.dump(pr,open('expanded.json','w'))
    
    
    metric=runpy.run_path(str(HERE/'holdout-rtmw3d-learn.py'))['metrics']
    d=testing
    base=json.load(open('expanded.json'))
    ids=[i for r in d for i in r[4]]
    x=np.array([[base[i].get(k,np.nan) for k in keys] for i in ids])
    assert [r['id'] for r in rr]==ids
    assert net.shape==x.shape
    ref=labels(d)
    rows=[{'id':i,'expected':{k:float(v) for k,v in zip(keys,a) if np.isfinite(v)}} for i,a in zip(ids,ref)]
    def smooth(a):
        from scipy.ndimage import gaussian_filter1d
        b=a.copy()
        start=0
        for r in d:
            end=start+len(r[4])
            for j in range(10):
                vals=a[start:end,j]
                for good,group in itertools.groupby(range(len(vals)),lambda i:np.isfinite(vals[i])):
                    ix=list(group)
                    if good:b[start+np.array(ix),j]=gaussian_filter1d(vals[ix],1,mode='nearest')
            start=end
        return b
    out={}
    candidate=.65*smooth(x)+.35*np.where(np.isfinite(net),net,x)
    candidate[:,2]=.65*x[:,2]+.35*np.where(np.isfinite(net[:,2]),net[:,2],x[:,2])
    candidate[:,3]=x[:,3]
    for name,a in [('candidate',candidate),('baseline',x),('smooth',smooth(x)),('blend',.65*x+.35*np.where(np.isfinite(net),net,x)),('smoothBlend',.65*smooth(x)+.35*np.where(np.isfinite(net),net,x))]:
        assert np.array_equal(np.isfinite(x),np.isfinite(a))
        pred={i:{k:float(v) for k,v in zip(keys,vs) if np.isfinite(v)} for i,vs in zip(ids,a)}
        if name=="candidate":Path("blend-predictions.json").write_text(json.dumps(pred,allow_nan=False))
        scores={}
        for task in ['all','Crouching','Lifting','SideOverhead']+sorted(test):
            subset=[r for r in rows if task=='all' or task in r['id'].split('-')[:2]]
            q={k:metric(subset,pred,k) for k in keys}
            scores[task]=q
            print(name,task,round(np.mean([v['mae'] for v in q.values()]),3),sum(v['finalPass'] for v in q.values()),[round(v['mae'],2) for v in q.values()] if task=='all' else '')
        out[name]=scores
    json.dump(out,open('comparison.json','w'),indent=2)

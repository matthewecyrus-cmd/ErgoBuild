"""Replay one trial at a time. Input files contain no reference positions."""
import itertools,json,runpy,joblib,zipfile,glob
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from spatial import features,local
here=Path(__file__).resolve().parent
def module(name):return runpy.run_path(str(here/(name+'.py')))
s=module('spatial-fit');arm=module('arm-fit');trees=module('vector-trees');policy=module('joint-policy')
api=s['api'];keys=api['keys']
def read(path):return json.loads(Path(path).read_text())
def models(tag):
    return ([dict(np.load(f'network-{tag}{k}.npz',allow_pickle=False)) for k in (201,202)],
            [dict(np.load(f'arm-{tag}-{k}.npz',allow_pickle=False)) for k in (38,39)],
            {j:joblib.load(f'vector-{tag}-{j}.joblib') for j in (0,2,4,6)},
            read(tag+'-params.json'))
def infer(rr,tr,x,pre,bundle):
    if not rr or len(rr)!=len(tr) or tr.shape[1:]!=(2,16,7):raise ValueError('Misaligned track')
    if len({(r['subject'],r['task'],r['camera']) for r in rr})!=1 or any('expected' in r for r in rr):raise ValueError('Require one blind trial')
    if any(b['frame']-a['frame']!=4 for a,b in zip(rr,rr[1:])):raise ValueError('Noncontinuous trial')
    nets,arms,forests,params=bundle
    valid=np.isfinite(tr[:,:,:,0]).any((1,2))
    f=api['features'](rr)[0][:,:90].reshape(len(rr),9,10)
    z=x.copy();t=x.copy();u=x.copy()
    for side in range(2):
        cols=[i^side for i in range(8)]+[8,9]
        prior=f[:,:,cols].copy()
        prior[:,:,9]*=1-2*side
        prior=prior.reshape(len(rr),-1)
        geo=features(tr,side)
        a=np.column_stack([geo,prior,local(prior,2)-prior,np.full(len(rr),side)]).astype('f')
        output=s['predict'](a,nets)
        for j in (0,2,4,6):
            k=j+side
            z[valid,k]=output[valid,j]
            tree=gaussian_filter1d(forests[j].predict(trees['select'](a,j)),.7,mode='nearest')
            t[valid,k]=np.clip(tree[valid],-180 if j==4 else 0,180)
        aa=np.column_stack([a[:,:180],a[:,920:],arm['arm_features'](tr,side)]).astype('f')
        anchor=a[:,[920,924]].copy()
        for j,col in enumerate([0,4]):
            fallback=np.ma.median(np.ma.masked_invalid(a[:,920+col:1010:10]),axis=1).filled(np.nan)
            anchor[:,j]=np.where(np.isfinite(anchor[:,j]),anchor[:,j],np.nan_to_num(fallback,nan=60 if j==0 else 20))
        predictions=[]
        for m in arms:
            inp=np.clip(np.nan_to_num((aa-m['mu'])/m['sd']),-4,4)
            predictions.append(api['original']['forward'](inp,[m[f'w{k}'] for k in range(6)]))
        arm_y=np.mean(predictions,axis=0)*arms[0]['scale']+arms[0]['center']
        u[:,[side,4+side]]=gaussian_filter1d(anchor+arm_y,.9,axis=0,mode='nearest')
    y=policy['correct'](x,z,t,policy['adjust'](pre,params))
    y[~valid]=x[~valid]
    for k in (0,1,4,5):
        y[valid,k]=np.clip(.75*y[valid,k]+.25*u[valid,k],0 if k<2 else -180,180)
    y[~np.isfinite(x)]=np.nan
    assert np.array_equal(np.isfinite(y),np.isfinite(x))
    return y
def replay():
    out={}
    for tag,pattern,held,pre in [('forward','input[0-3].zip',api['second'],read('locked-predictions.json')['blend']),('reverse','fresh-temporal-*.zip',api['test'],read('blend-predictions.json'))]:
        bundle=models(tag)
        base=read(tag+'-predictions.json')
        for path in sorted(glob.glob(pattern)):
            with zipfile.ZipFile(path) as z:
                rows=json.loads(z.read('temporal-predictions.json'))['rows']
            for g,items in itertools.groupby(rows,lambda r:(r['subject'],r['task'],r['camera'])):
                rr=list(items)
                assert g[0] in held
                data=np.load('tracks/'+'-'.join(map(str,g))+'.npz',allow_pickle=False)
                assert np.array_equal(data['frames'],[r['frame'] for r in rr])
                y=infer(rr,data['tracks'],policy['matrix'](base,rr),policy['matrix'](pre,rr),bundle)
                for r,a in zip(rr,y):
                    i=r['id'];assert i not in out
                    out[i]={k:float(v) for k,v in zip(keys,a) if np.isfinite(v)}
                    assert set(out[i])==set(base[i])
    assert len(out)==21042
    Path('replayed.json').write_text(json.dumps(out,allow_nan=False))
if __name__=='__main__':replay()

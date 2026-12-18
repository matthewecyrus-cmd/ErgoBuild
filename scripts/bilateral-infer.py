"""Label-free offline inference. Use only trusted locally generated model bundles."""
from pathlib import Path
import json,runpy,joblib,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
api=runpy.run_path(str(Path(__file__).with_name('bilateral.py')))
keys=api['keys']
def correct(rr,baseline,models,params):
    if not rr:return {}
    assert len({(r['subject'],r['task'],r['camera']) for r in rr})==1
    assert len(rr)==len(set(r['id'] for r in rr))
    assert all('expected' not in r for r in rr)
    a=api['features'](rr)[0][:,:90].reshape(len(rr),9,10)
    x=np.array([[baseline[r['id']].get(k,np.nan) for k in keys] for r in rr])
    y=x.copy()
    for j in (0,2,4,6):
        for side in (0,1):
            k=j+side
            if k==6:continue
            z=gaussian_filter1d(models[j].predict(api['build'](a,side,j)),.85,mode='nearest')
            z=np.clip(z,-180 if j==4 else 0,180)
            y[:,k]+=(z-x[:,k])*(1 if k==3 else .5)
            if k in (5,7):
                c=params[keys[k]]
                y[:,k]+=np.clip(c[0]+api['regressors'](np.nan_to_num(x),k)@c[1:],-10,10)
    assert np.array_equal(np.isfinite(x),np.isfinite(y))
    return {r['id']:{k:float(q) for k,q in zip(keys,v) if np.isfinite(q)} for r,v in zip(rr,y)}
def bundle(tag):
    return {j:joblib.load(tag+str(j)+'.joblib') for j in (0,2,4,6)},json.loads(Path(tag+'-params.json').read_text())
if __name__=='__main__':
    tag,source,prior,output=sys.argv[1:]
    rr=json.loads(Path(source).read_text())['rows']
    base=json.loads(Path(prior).read_text())
    import itertools
    models,params=bundle(tag)
    result={}
    for _,rs in itertools.groupby(rr,lambda r:(r['subject'],r['task'],r['camera'])):
        result.update(correct(list(rs),base,models,params))
    assert len(result)==len(rr)
    Path(output).write_text(json.dumps(result,allow_nan=False))

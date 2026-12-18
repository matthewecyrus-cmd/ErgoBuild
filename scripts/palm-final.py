"""Combine estimates before opening references. Preserve every source mask."""
from palm import *
def read(path):return json.loads(Path(path).read_text())
def combine(base,estimates):
    assert set(base)==set(estimates)
    out={}
    for i,a in base.items():
        out[i]=a.copy()
        for k,(tree,network,motion) in estimates[i].items():
            if k not in a:continue
            w=(.2,0,.4,.4) if k.endswith('Elbow') else ((1/3,1/3,1/3,0) if k=='leftUpper' else (.5,0,.25,.25))
            out[i][k]=float(np.clip(np.dot(w,[a[k],tree,network,motion]),0 if k.endswith('Elbow') else -180,180))
    return out
base=read('replayed.json')
candidate=combine(base,read('arm-estimates.json'))
Path('palm-replay.json').write_text(json.dumps(candidate,allow_nan=False))
rows=[dict(id=r['id'],expected={k:float(q) for k,q in zip(keys,v) if np.isfinite(q)}) for g,rr,y in api['load_trials']() if g[0] not in api['train'] for r,v in zip(rr,y)]
assert len(rows)==len(set(r['id'] for r in rows))==len(candidate)==21042
out=api['report'](rows,base,candidate)
for sub in sorted(api['test']|api['second']):
    for task in ('Crouching','SideOverhead','Lifting'):
        for cam in (0,2):
            label=f'{sub}-{task}-{cam}'
            subset=[r for r in rows if r['id'].startswith(label+'-')]
            assert subset
            out[label]={n:{k:api['score'](subset,p,k) for k in keys} for n,p in [('baseline',base),('candidate',candidate)]}
json.dump(out,open('palm-final.json','w'),indent=2,allow_nan=False)

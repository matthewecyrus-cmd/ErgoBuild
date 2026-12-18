"""Score after replay. Include every reference opportunity and all previously tested groups."""
from pathlib import Path
import runpy,json,numpy as np
here=Path(__file__).resolve().parent
api=runpy.run_path(str(here/'bilateral.py'))
keys=api['keys']
def read(path):return json.loads(Path(path).read_text())
ref=read('joint-policy-predictions.json');arm=read('arm.json')
base={**read('forward-predictions.json'),**read('reverse-predictions.json')}
candidate=read('replayed.json')
assert set(ref)==set(candidate)==set(base)
diff=[]
for i,a in candidate.items():
    assert set(a)==set(ref[i])==set(base[i])
    for k,v in a.items():
        expected=ref[i][k]
        if k in arm[i]:expected=np.clip(.75*expected+.25*arm[i][k],0 if k.endswith('Elbow') else -180,180)
        diff.append(abs(v-expected))
print('REPLAY',len(diff),max(diff))
assert len(diff)==209677 and max(diff)<1e-6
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
json.dump(out,open('spatial-final.json','w'),indent=2,allow_nan=False)

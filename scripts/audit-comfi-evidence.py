"""Run beside evidence.zip and fresh-temporal-0.zip through fresh-temporal-3.zip."""
import json, math, statistics as st, zipfile, hashlib
from collections import defaultdict

def band(k,x):
    if k.endswith('Knee'): return (x>=30)+(x>60)
    if k.endswith('Elbow'): return 60<=x<=100
    if k.endswith('Upper'): return 1 if abs(x)<=20 else 2 if x<=45 else 3 if x<=90 else 4
    if k=='trunkSide': return abs(x)>10
    if k=='trunkPitch': return 1 if x==0 else 2 if abs(x)<=20 else 3 if x<=60 else 4

with zipfile.ZipFile('evidence.zip') as z:
    d=json.loads(z.read('verified-accuracy-evidence.json'))
    secondary=json.loads(z.read('expanded-sequence-validation.json'))
    assert secondary['methods']==d['methods']
keys=d['methods']['full_base']['overall'].keys()
obs=defaultdict(list)
seen=set()
trials=defaultdict(list)
for i in range(4):
    with zipfile.ZipFile(f'fresh-temporal-{i}.zip') as z:
        p=json.loads(z.read('fresh-predictions.json'))
        ref=json.loads(z.read('temporal-reference.json'))
        raw=z.read('temporal-predictions.json')
        assert hashlib.sha256(raw).hexdigest()==p['sourceSHA256']
        assert p['modelSHA256']==d['primarySHA256'] and p['rank']==i and p['subject']==d['cohort'][i]
        rows=json.loads(raw)['rows']
        assert set(ref)=={r['id'] for r in rows} and len(rows)==len(ref) and not seen.intersection(ref)
        seen.update(ref)
        for r in rows:
            assert r['subject']==p['subject'] and 'expected' not in r
            trials[r['subject'],r['task'],r['camera']].append(r['frame'])
        for name,pr in p['predictions'].items():
            for fid,target in ref.items():
                for k,y in target.items():
                    x=pr.get(fid,{}).get(k)
                    obs[name,k].append((x,y))
assert len(trials)==24 and len(seen)==10970
assert all(sorted(v)==list(range(0,4*len(v),4)) for v in trials.values())
for (name,k),values in obs.items():
    q=d['methods'][name]['overall'][k]
    pairs=[(x,y) for x,y in values if x is not None]
    errs=sorted(abs((x-y+180)%360-180) for x,y in pairs)
    n=len(errs)
    assert n==q['available'] and len(values)==q['reference']
    agree=st.mean(band(k,x)==band(k,y) for x,y in pairs) if band(k,0)!=None else None
    assert agree==q['bandAgreement']
    assert math.isclose(st.mean(errs),q['mae']) and math.isclose(errs[math.ceil(.9*n)-1],q['p90'])
    assert math.isclose(n/len(values),q['coverage'])
assert len(obs)==30
for name,a in d['methods'].items():
    for k,q in a['overall'].items():
        assert q['finalPass']==(q['mae']<=5 and q['p90']<=10 and q['coverage']>=.95 and (q['bandAgreement'] is None or q['bandAgreement']>=.85))
    assert math.isclose(st.mean(q['mae'] for q in a['overall'].values()),d['summary'][name]['macroMAE'])
    for k,q in a['overall'].items():
        by=[v[k] for v in a['byTaskView'].values()]
        assert sum(m['available'] for m in by)==q['available']
        assert math.isclose(sum(m['mae']*m['available'] for m in by)/q['available'],q['mae'])
    print(name, d['summary'][name])
    print('All six strata:',[k for k in keys if all(v[k]['finalPass'] for v in a['byTaskView'].values())])
print('Matched primary MAE:',st.mean(v['candidateMAE'] for v in d['primaryMatchedVsRaw'].values()))
print('Verified',len(seen),'samples',len(trials),'trials')

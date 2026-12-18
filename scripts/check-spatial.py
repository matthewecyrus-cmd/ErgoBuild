"""Independent regression audit of predictions and cohort coverage. Never fits or adjusts angles."""
import json,glob,zipfile,math,statistics
from pathlib import Path
def band(k,x):
    if k.endswith('Elbow'):return 60<=x<=100
    if k.endswith('Knee'):return (x>=30)+(x>60)
    if k.endswith('Upper'):return 1 if abs(x)<=20 else 2 if x<=45 else 3 if x<=90 else 4
    if k=='trunkSide':return abs(x)>10
    if k=='trunkPitch':return 1 if x==0 else 2 if abs(x)<=20 else 3 if x<=60 else 4
def read(file):return json.loads(Path(file).read_text())
d=read('spatial-final.json')
pred=read('replayed.json')
prior={**read('forward-predictions.json'),**read('reverse-predictions.json')}
refs={}
for file in glob.glob('fresh-temporal-*.zip')+glob.glob('input[0-3].zip'):
    with zipfile.ZipFile(file) as z:
        part=json.loads(z.read('temporal-reference.json'))
        assert not refs.keys()&part.keys()
        refs.update(part)
assert refs.keys()==prior.keys()==pred.keys() and len(pred)==21042
assert all(prior[i].keys()==pred[i].keys() for i in refs)
assert all(prior[i].get(k)==pred[i].get(k) for i in refs for k in ('leftElevation','trunkPitch','trunkSide'))
groups={i.rsplit('-',1)[0] for i in refs}
assert len(groups)==48 and groups.issubset(d)
for group,results in d.items():
    subset=[i for i in refs if group=='overall' or group in (i.split('-')[0],i.split('-')[1],'-'.join(i.split('-')[1:3]),i.rsplit('-',1)[0])]
    assert subset
    for name,p in [('candidate',pred),('baseline',prior)]:
        for k,m in results[name].items():
            valid=[i for i in subset if k in refs[i]]
            pairs=[(p[i][k],refs[i][k]) for i in valid if k in p[i]]
            n=len(pairs)
            assert n==m['available'] and len(valid)==m['reference']
            if not n:
                assert not m['finalPass']
                continue
            errors=sorted(abs((a-b+180)%360-180) for a,b in pairs)
            mae=statistics.mean(errors);p90=errors[math.ceil(.9*n)-1]
            coverage=n/len(valid)
            agreement=None if k.endswith('Elevation') else statistics.mean(band(k,a)==band(k,b) for a,b in pairs)
            assert abs(m['mae']-mae)<1e-9 and abs(m['p90']-p90)<1e-9
            assert coverage==m['coverage'] and agreement==m['bandAgreement']
            assert m['finalPass']==(mae<=5 and p90<=10 and coverage>=.95 and (agreement is None or agreement>=.85))
print('Recalculated',len(d)*20,'summaries. All masks, errors, bands and gates agree.')
for name in ('baseline','candidate'):
    v=d['overall'][name].values()
    print(name,statistics.mean(a['mae'] for a in v),statistics.mean(a['coverage'] for a in v),sum(a['finalPass'] for a in v))

"""Recompute summary statistics independently for development and blind data."""
import math,statistics,json,zipfile,glob
from pathlib import Path
def read(f):return json.loads(Path(f).read_text())
def band(k,x):
    if k.endswith('Elbow'):return 60<=x<=100
    if k.endswith('Upper'):return 1 if abs(x)<=20 else 2 if x<=45 else 3 if x<=90 else 4
def verify(d,pred,refs):
    assert set(refs)==set(pred)
    for g,results in d.items():
        group=[i for i in refs if g=='overall' or g in (i.split('-')[0],i.split('-')[1],'-'.join(i.split('-')[1:3]),i.rsplit('-',1)[0])]
        assert group
        for k,m in results.items():
            valid=[i for i in group if k in refs[i]]
            pairs=[(pred[i][k],refs[i][k]) for i in valid if k in pred[i]]
            n=len(pairs)
            assert n==m['available'] and len(valid)==m['reference']
            assert n and all(math.isfinite(a) and math.isfinite(b) for a,b in pairs)
            errors=sorted(abs((a-b+180)%360-180) for a,b in pairs)
            mae=statistics.mean(errors);p90=errors[math.ceil(.9*n)-1]
            coverage=n/len(valid)
            agreement=statistics.mean(band(k,a)==band(k,b) for a,b in pairs)
            assert abs(m['mae']-mae)<1e-9 and abs(m['p90']-p90)<1e-9
            assert coverage==m['coverage'] and agreement==m['bandAgreement']
            assert m['finalPass']==(mae<=5 and p90<=10 and coverage>=.95 and agreement>=.85)
    print(len(d)*3,'independently checked scores')
if __name__=='__main__':
    refs={}
    for file in glob.glob('fresh-temporal-*.zip')+glob.glob('input[0-3].zip'):
        with zipfile.ZipFile(file) as z:
            part=json.loads(z.read('temporal-reference.json'))
            assert not refs.keys()&part.keys()
            refs.update(part)
    prior=read('palm-replay.json')
    dev=read('development-arms.json')
    assert len(dev)==21042 and all(prior[i].keys()==dev[i].keys() for i in prior)
    assert all(prior[i][k]==dev[i][k] for i in prior for k in prior[i] if k not in ('leftElbow','rightElbow','rightUpper'))
    verify(read('development-scores.json'),dev,refs)
    refs={}
    for file in glob.glob('blindref/*.json'):
        for c in [0,2]:
            for j,a in enumerate(read(file)['angles']):
                refs[f'{Path(file).stem}-{c}-{j*4}']=a
    verify(read('independent-scores.json'),read('independent-arms.json'),refs)

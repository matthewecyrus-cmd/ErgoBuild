"""Replay alternative fusion rules after unblinding. Does not replace locked predictions."""
import json,hashlib,runpy,zipfile,glob,math
from pathlib import Path
from collections import defaultdict
here=Path(__file__).resolve().parent
verify=runpy.run_path(str(here/'arm-audit.py'))['verify']
metric=runpy.run_path(str(here/'holdout-rtmw3d-learn.py'))['metrics']
targets=('leftElbow','rightElbow','rightUpper')
def read(p):return json.loads(Path(p).read_text())
def predict(mode):
    sources=[read(f'{m}-{mode}.json') for m in ('seqarm','limb','compact','armtree','axis')]
    frozen=read(('independent' if mode=='all' else 'standalone')+'-arms.json')
    assert all(r.keys()==frozen.keys() for r in sources)
    methods={n:{} for n in ('frozen','mean','minus_one','ensemble','range_experiment','left_revision')}
    for i,orig in frozen.items():
        for d in methods.values():d[i]={}
        for k,v in orig.items():
            assert k in targets
            s,l,c,t,a=[r[i][k] for r in sources]
            if k.endswith('Elbow'):
                mean=(s[0]+l[0]+c[0])/3
                minus=max(0,min(180,mean-1))
                blend=minus
                calibrated=minus
            else:
                mean=minus=(s[1]+l[1])/2
                blend=(mean+c[0]+t+a[0])/4
                # Explicitly exploratory. Centers and widths chosen after examining
                # errors on the last two people. Never use for frozen scoring.
                calibrated=blend+4*(math.exp(-((blend-10)/25)**2)+math.exp(-((blend-90)/25)**2)-math.exp(-((blend-55)/12)**2))
                calibrated=max(-180,min(180,calibrated))
            revision=v
            if k=='leftElbow':
                center=(s[0]+c[0]+a[0])/3
                revision=min(180,max(0,center+math.tanh((center-65)/10)))
            for name,value in zip(methods,(v,mean,minus,blend,calibrated,revision)):
                assert math.isfinite(value)
                methods[name][i][k]=value
    return methods
def references(mode):
    refs={}
    if mode=='all':
        for path in sorted(Path('blindref').glob('*.json')):
            ref=read(path)
            for c in (0,2):
                for j,v in enumerate(ref['angles']):refs[f'{path.stem}-{c}-{4*j}']=v
    else:
        for p in glob.glob('fresh-temporal-*.zip')+glob.glob('input[0-3].zip'):
            with zipfile.ZipFile(p) as z:
                group=json.loads(z.read('temporal-reference.json'))
                assert not refs.keys()&group.keys()
                refs.update(group)
    return refs
def compare(mode):
    predictions=predict(mode)
    refs=references(mode)
    assert len(refs)==(5454 if mode=='all' else 21042)
    groups=defaultdict(list)
    for i,v in refs.items():
        sub,t,c,_=i.split('-')
        for g in ('overall',sub,t,t+'-'+c,i.rsplit('-',1)[0]):
            groups[g].append(dict(id=i,expected=v))
    out={}
    for name,p in predictions.items():
        assert set(p)==set(refs)
        d={g:{k:metric(rows,p,k) for k in targets} for g,rows in groups.items()}
        verify(d,p,refs)
        if name=='frozen':
            before=read(('independent' if mode=='all' else 'standalone')+'-scores.json')
            assert d==before
        if name=='left_revision':
            for k in ('rightElbow','rightUpper'):
                assert all(p[i][k]==predictions['frozen'][i][k] for i in p if k in p[i])
            new=d['overall']['leftElbow']
            original=out['frozen']['overall']['leftElbow']
            assert all(new[k]<original[k] for k in ('mae','p90'))
            assert new['bandAgreement']>=original['bandAgreement']
        print(mode,name,[(round(m['mae'],3),round(m['p90'],3),round(m['bandAgreement'],4),m['finalPass']) for m in d['overall'].values()])
        out[name]=d
    return out
if __name__=='__main__':
    for line in Path('arm-lock.txt').read_text().splitlines():
        file,_,digest=line.split()
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
    for mode in ('all','loo'):
        out=compare(mode)
        Path('arm-comparison-'+mode+'.json').write_text(json.dumps(out,indent=2,allow_nan=False))

"""Cross-check pooled and per-trial metrics without importing model or score code."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def metrics(p,y,upper):
    valid=np.isfinite(y)
    use=valid & np.isfinite(p)
    error=np.abs((p[use]-y[use]+180)%360-180)
    def band(a):
        if upper:
            return np.select([abs(a)<=20,a<=45,a<=90],[1,2,3],default=4)
        return (60<=a)&(a<=100)
    mae=float(error.mean())
    p90=float(np.quantile(error,.9,method='inverted_cdf'))
    coverage=float(use.sum()/valid.sum())
    agree=float(np.mean(band(p[use])==band(y[use])))
    return dict(reference=int(valid.sum()),available=len(error),mae=mae,p90=p90,
                coverage=coverage,bandAgreement=agree,
                finalPass=mae<=5 and p90<=10 and coverage>=.95 and agree>=.85)


def run():
    file=Path('trajectory-out.json')
    report=json.loads(Path('trajectory-summary.json').read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest()!=report['sha256']:
        raise ValueError('Prediction digest mismatch')
    rows=json.loads(file.read_text())
    pooled={}
    seen=set()
    for group in ('control','views','activities'):
        trials=rows[group]
        expected=report['groups'][group]['robust']
        if len(trials)!=12 or seen.intersection(trials):
            raise ValueError(group)
        seen.update(trials)
        passed=[]
        for name,r in trials.items():
            folder='frozen-references' if group=='activities' else '17272089170'
            ref=json.loads(Path(folder,name.rsplit('-',1)[0]+'.json').read_text())
            if ref['count']!=r['count'] or len(r['robust'])!=len(ref['angles']):
                raise ValueError(name)
            ok=True
            for key in ('leftElbow','rightElbow','rightUpper'):
                pairs=np.array([(p.get(key,np.nan),y.get(key,np.nan))
                                for p,y in zip(r['robust'],ref['angles'],strict=True)])
                result=metrics(*pairs.T,key=='rightUpper')
                if result['coverage']<.95:
                    raise ValueError('Coverage below floor for '+name)
                for k,v in result.items():
                    if not math.isclose(v,expected['metrics'][name][key][k],abs_tol=1e-9):
                        raise ValueError((name,key,k))
                ok &= result['finalPass']
                pooled.setdefault(key,[]).append(pairs)
            if ok:
                passed.append(name)
        if set(passed)!=set(expected['passed']):
            raise ValueError(group)
    summary={k:metrics(*np.vstack(v).T,k=='rightUpper') for k,v in pooled.items()}
    report['pooled']=summary
    Path('trajectory-audit.json').write_text(json.dumps(report,separators=(',',':'),allow_nan=False))
    print(summary)


if __name__=='__main__':
    run()

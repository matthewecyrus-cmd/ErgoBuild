"""Assess the pre-existing recording screen separately from raw prediction accuracy."""
import json
from pathlib import Path
import numpy as np
from arm_support import fit,signature,distance


def analyze(group,model):
    predictions=json.loads(Path(f'frozen-{group}.json').read_text())
    scores=json.loads(Path(f'frozen-{group}-scores.json').read_text())['metrics']
    trials={}
    for name,trial in predictions.items():
        if group in ('research','alternate'):
            f=np.load(Path(group)/(name+'.npz'))
            a,b=f['a'],f['b']
        else:
            root=Path('independent' if group=='control' else 'frozen-'+name.rsplit('-',1)[0])
            a,b=(np.load(root/d/(name+'.npz'))['tracks'] for d in ('arms','tracks'))
        ratio=float(distance(signature(a,b),model))
        passed=[k for k,m in scores[name].items() if m['finalPass']]
        trials[name]=dict(ratio=ratio if np.isfinite(ratio) else None,supported=bool(ratio<=1),
                          passed=passed,samples=len(trial['rows']))
    return dict(total=len(trials),supported=sum(r['supported'] for r in trials.values()),
                allPass=sum(len(r['passed'])==3 for r in trials.values()),
                supportedButFailed=sum(r['supported'] and len(r['passed'])<3 for r in trials.values()),
                trials=trials)


if __name__=='__main__':
    model=fit()
    data={g:analyze(g,model) for g in ['control','views','activities','research','alternate']}
    for g,r in data.items():
        print(g,{k:v for k,v in r.items() if k!='trials'})
    Path('frozen-screen.json').write_text(json.dumps(data,indent=2,allow_nan=False))

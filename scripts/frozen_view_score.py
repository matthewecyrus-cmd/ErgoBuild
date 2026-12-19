"""Score already saved predictions with the unchanged project gates."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from score_single_review import score,KEYS
from external_arm_score import reference
from frozen_view_predict import EXTERNAL,SUBJECTS,ORIGINAL,ADDITIONAL


def evaluate(group):
    file=Path('frozen-'+group+'.json')
    trials=json.loads(file.read_text())
    rows={}
    predictions={}
    external=group in ('research','alternate')
    expected=EXTERNAL if external else [f'{s}-{t}-{c}' for s in SUBJECTS
        for t in (ADDITIONAL if group=='activities' else ORIGINAL)
        for c in ((4,6) if group=='views' else (0,2))]
    assert sorted(trials)==sorted(expected)
    for name,trial in trials.items():
        count=trial['count']
        if external:
            ref=np.load('reference/'+name+'.npz')
            delta=int(ref['count'])-count
            assert delta in (0,1)
            targets=[{k:float(x) for k,x in zip(KEYS,r) if np.isfinite(x)} for r in reference(ref['p'])[0]]
            groups=['common',name]+(['exact'] if delta==0 else [])
            assert len(trial['rows'])==(count+2)//3
            targets=targets[:len(trial['rows'])]
        else:
            sub,task,cam=name.split('-')
            root='frozen-references' if group=='activities' else '17272089170'
            ref=json.loads(Path(f'{root}/{sub}-{task}.json').read_text())
            assert ref['count']==count,(name,ref['count'],count)
            targets=ref['angles']
            groups=['overall',name,task,sub,'camera'+cam]
        for j,(pred,target) in enumerate(zip(trial['rows'],targets,strict=True)):
            key=name+'-'+str(j)
            predictions[key]=pred
            for g in groups:
                rows.setdefault(g,[]).append(dict(id=key,expected=target))
    metrics={g:{k:score(rr,predictions,k) for k in KEYS} for g,rr in rows.items()}
    for g,m in metrics.items():
        if g not in trials:
            print(group,g,len(rows[g]),[(round(v['mae'],3),round(v['p90'],3),round(v['coverage'],4),round(v['bandAgreement'],4),v['finalPass']) for v in m.values()])
    return dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),metrics=metrics)


if __name__=='__main__':
    for group in sys.argv[1:]:
        Path(f'frozen-{group}-scores.json').write_text(json.dumps(evaluate(group),indent=2,allow_nan=False))

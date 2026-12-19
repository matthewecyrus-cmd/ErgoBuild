"""Read frozen single-camera outputs and independently check all four gates."""
from pathlib import Path
import json,math,statistics,runpy,hashlib
import numpy as np
from segment import labels
from single_arm_review import KEYS
api=runpy.run_path(str(Path(__file__).with_name('holdout-rtmw3d-learn.py')))


def score(rows,p,key):
    m=api['metrics'](rows,p,key)
    valid=[r for r in rows if key in r['expected']]
    pairs=[(p[r['id']][key],r['expected'][key]) for r in valid if key in p[r['id']]]
    def band(a):
        if key.endswith('Elbow'):return 60<=a<=100
        return 1 if abs(a)<=20 else 2 if a<=45 else 3 if a<=90 else 4
    errors=sorted(abs(math.remainder(a-b,360)) for a,b in pairs)
    mae=statistics.mean(errors)
    p90=errors[math.ceil(.9*len(errors))-1]
    coverage=len(errors)/len(valid)
    agreement=statistics.mean(band(a)==band(b) for a,b in pairs)
    for k,x in zip(('mae','p90','coverage','bandAgreement'),(mae,p90,coverage,agreement)):
        assert abs(m[k]-x)<1e-8
    assert m['finalPass']==(mae<=5 and p90<=10 and coverage>=.95 and agreement>=.85)
    return m


def evaluate(tag):
    file=Path(f'single-{tag}.json')
    methods=json.loads(file.read_text())
    main=methods['motion']
    review=tag=='review'
    subjects={'4801','4827'} if review else set('3361 4162 4216 4279 4509 4612 4665 4687'.split())
    rows=[]
    for sub in sorted(subjects):
        for task in ['Lifting','Crouching','SideOverhead']:
            name=sub+'-'+task
            if review:
                ref=json.loads(Path('17272089170/'+name+'.json').read_text())
                angles=ref['angles']
            else:
                p=np.load('geometry/'+name+'.npz')['points']
                y=np.column_stack((labels(p,0)[:,0],labels(p,1)[:,:2]))
                angles=[{k:float(v) for k,v in zip(KEYS,row) if np.isfinite(v)} for row in y]
            for cam in ('0','2'):
                trial=name+'-'+cam
                if review:
                    assert int(np.load('independent/tracks/'+trial+'.npz')['count'])==ref['count']
                for j,a in enumerate(angles):
                    rows.append(dict(id=trial+'-'+str(4*j),expected=a))
    ids={r['id'] for r in rows}
    assert len(ids)==len(rows)==(5454 if review else 21042)
    for pred in methods.values():
        assert pred.keys()==ids
        assert all(pred[i][k]==main[i][k] for i in ids for k in KEYS[:2])
    groups={'overall':rows}
    for r in rows:
        sub,task,c,j=r['id'].split('-')
        for key in (sub,'camera'+c,task,r['id'].rsplit('-',1)[0]):
            groups.setdefault(key,[]).append(r)
    result={g:{key:score(rr,main,key) for key in KEYS} for g,rr in groups.items()}
    for g in ['overall',*sorted(subjects),'camera0','camera2']:
        print(tag,g,[(round(m['mae'],3),round(m['p90'],3),round(m['coverage'],4),round(m['bandAgreement'],4),m['finalPass']) for m in result[g].values()])
    ablation={k:score(rows,p,'rightUpper') for k,p in methods.items()}
    print({k:(m['available'],round(m['mae'],4),round(m['p90'],4)) for k,m in ablation.items()})
    return dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),scores=result,upperComparison=ablation)


if __name__=='__main__':
    results={tag:evaluate(tag) for tag in ('review','development')}
    for tag,data in results.items():
        Path('single-'+tag+'-scores.json').write_text(json.dumps(data,indent=2,allow_nan=False))

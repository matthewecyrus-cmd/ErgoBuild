"""Keep single-camera inference and scoring separate. Never fit on a test participant."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from frozen_view_predict import SUBJECTS,ORIGINAL,ADDITIONAL,infer
from single_arm_review import KEYS
from score_single_review import score

GROUPS=('control','views','activities')
def generate(tag):
    assert tag in ('matched','expanded')
    nets={model:[dict(np.load(f'{model}-{tag}-{seed}.npz')) for seed in seeds]
          for model,seeds in [('seqarm',(78,79)),('limb',(70,71)),('compact',(87,88))]}
    out={}
    for group in GROUPS:
        out[group]={}
        for subject in SUBJECTS:
            for task in ADDITIONAL if group=='activities' else ORIGINAL:
                root=Path('independent') if group=='control' else Path(f'frozen-{subject}-{task}')
                for cam in ((4,6) if group=='views' else (0,2)):
                    name=f'{subject}-{task}-{cam}'
                    a,b=(np.load(root/folder/(name+'.npz')) for folder in ('arms','tracks'))
                    assert np.array_equal(a['frames'],b['frames'])
                    assert np.array_equal(b['frames'],np.arange(0,int(b['count']),4))
                    out[group][name]=dict(count=int(b['count']),rows=infer(a['tracks'],b['tracks'],nets))
    file=Path(tag+'-out.json')
    file.write_text(json.dumps(out,sort_keys=True,allow_nan=False))
    print(file,hashlib.sha256(file.read_bytes()).hexdigest())


def evaluate():
    paths=[Path(tag+'-out.json') for tag in ('matched','expanded')]
    raw=[json.loads(p.read_text()) for p in paths]
    results=dict(hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    for group in GROUPS:
        inputs=[json.loads(Path('frozen-'+group+'.json').read_text())]+[d[group] for d in raw]
        assert len(inputs[0])==12 and all(r.keys()==inputs[0].keys() for r in inputs)
        pred={key:{} for key in ('previous','matched','expanded')}
        subsets={}
        for name in inputs[0]:
            sub,task,cam=name.split('-')
            folder='frozen-references' if group=='activities' else '17272089170'
            ref=json.loads(Path(folder,f'{sub}-{task}.json').read_text())
            for method,source in zip(pred,inputs):
                trial=source[name]
                assert ref['count']==trial['count'] and len(trial['rows'])==len(ref['angles'])
                for i,row in enumerate(trial['rows']):
                    pred[method][name+'-'+str(i)]=row
            for i,expected in enumerate(ref['angles']):
                for key in ('overall',sub,task,'camera'+cam,name):
                    subsets.setdefault(key,[]).append(dict(id=name+'-'+str(i),expected=expected))
        results[group]={}
        for subset,rows in subsets.items():
            metrics={method:{k:score(rows,p,k) for k in KEYS} for method,p in pred.items()}
            shared=[r for r in rows if all('rightUpper' in p[r['id']] for p in pred.values())]
            metrics['sharedUpper']={m:{k:v for k,v in score(shared,p,'rightUpper').items()
                                       if k in ('mae','p90','available')} for m,p in pred.items()}
            results[group][subset]=metrics
            if subset=='overall':
                for m in pred:
                    print(group,m,[(round(r['mae'],3),round(r['p90'],3),r['finalPass']) for r in metrics[m].values()])
    Path('expanded-results.json').write_text(json.dumps(results,indent=1,allow_nan=False))


if __name__=='__main__':
    if sys.argv[1]=='score':evaluate()
    else:generate(sys.argv[1])

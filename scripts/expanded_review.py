"""Offline candidate only. Preserve existing predictions for supported inputs.
Every recording stays in the benchmark, including previously unsupported inputs.
"""
from pathlib import Path
import json
import numpy as np
from arm_support import fit,signature,distance
from frozen_view_predict import infer,load_models
from single_arm_review import KEYS
from score_single_review import score
from expanded_eval import GROUPS


def choose(a,b,model):
    ratio=distance(signature(a,b),model)
    if not np.isfinite(ratio):
        raise ValueError('Invalid trial features')
    return ('expanded' if ratio>1 else 'previous'),float(ratio)


def networks():
    return {'previous':load_models(),'expanded':{
        name:[dict(np.load(f'{name}-expanded-{seed}.npz')) for seed in seeds]
        for name,seeds in [('seqarm',(78,79)),('limb',(70,71)),('compact',(87,88))]}}


def review(a,b,model,nets):
    source,ratio=choose(a,b,model)
    return dict(source=source,ratio=ratio,angles=infer(a,b,nets[source]))


def run():
    model=fit()
    nets=networks()
    expanded=json.loads(Path('expanded-out.json').read_text())
    results={}
    for group in GROUPS:
        previous=json.loads(Path(f'frozen-{group}.json').read_text())
        assert previous.keys()==expanded[group].keys() and len(previous)==12
        predictions={}
        selection={}
        for name in sorted(previous):
            root=Path('independent' if group=='control' else 'frozen-'+name.rsplit('-',1)[0])
            a,b=(np.load(root/d/(name+'.npz'))['tracks'] for d in ('arms','tracks'))
            trial=review(a,b,model,nets)
            source=trial['source']
            original=(previous if source=='previous' else expanded[group])[name]['rows']
            assert original==trial['angles']
            selection[name]=dict(source=source,ratio=trial['ratio'])
            for i,row in enumerate(trial['angles']):
                predictions[name+'-'+str(i)]=row
        groups={}
        for name in selection:
            sub,task,cam=name.split('-')
            folder='frozen-references' if group=='activities' else '17272089170'
            ref=json.loads(Path(folder,f'{sub}-{task}.json').read_text())
            assert ref['count']==previous[name]['count']
            for i,expected in enumerate(ref['angles']):
                for key in ('overall',sub,task,'camera'+cam,name):
                    groups.setdefault(key,[]).append(dict(id=name+'-'+str(i),expected=expected))
        assert set(predictions)=={r['id'] for r in groups['overall']}
        metrics={g:{k:score(rows,predictions,k) for k in KEYS} for g,rows in groups.items()}
        results[group]=dict(selection=selection,metrics=metrics)
        print(group,sum(d['source']=='expanded' for d in selection.values()),metrics['overall'],flush=True)
    Path('expanded-review.json').write_text(json.dumps(results,indent=1,allow_nan=False))


if __name__=='__main__':
    run()

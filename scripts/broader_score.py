"""Audit scored outputs only after inference has completed."""
import json,hashlib
from pathlib import Path
from expanded_eval import GROUPS
from score_single_review import score,KEYS


def evaluate(data):
    all_scores={}
    for group in GROUPS:
        trials=data[group]
        prior=json.loads(Path('expanded-out.json').read_text())[group]
        assert len(trials)==12 and trials.keys()==prior.keys()
        pred={m:{} for m in ('expanded','broader','reach','cautious','review')}
        sets={}
        for name,trial in trials.items():
            sub,task,cam=name.split('-')
            folder='frozen-references' if group=='activities' else '17272089170'
            ref=json.loads(Path(folder,f'{sub}-{task}.json').read_text())
            assert ref['count']==trial['count']==prior[name]['count']
            for method,values in pred.items():
                rows=prior[name]['rows'] if method=='expanded' else trial[method]
                assert len(rows)==len(ref['angles'])
                for i,r in enumerate(rows):
                    values[name+'-'+str(i)]=r
            for i,row in enumerate(ref['angles']):
                for key in ('overall',name,sub,task,'camera'+cam):
                    sets.setdefault(key,[]).append(dict(id=name+'-'+str(i),expected=row))
        result={}
        for key,rows in sets.items():
            result[key]={method:{k:score(rows,p,k) for k in KEYS} for method,p in pred.items()}
            shared=[r for r in rows if all('rightUpper' in p[r['id']] for p in pred.values())]
            result[key]['commonUpper']={m:{k:v for k,v in score(shared,p,'rightUpper').items()
                                           if k in ('available','mae','p90')} for m,p in pred.items()}
        for m in pred:
            print(group,m,[(round(v['mae'],3),round(v['p90'],3),round(v['bandAgreement'],3),v['finalPass'])
                           for v in result['overall'][m].values()])
        Path(f'broader-{group}-scores.json').write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
        all_scores[group]={'metrics':result['overall'],'passedTrials':{m:sum(all(v['finalPass'] for v in result[n][m].values()) for n in trials) for m in pred}}
    return all_scores


if __name__=='__main__':
    file=Path('broader-out.json')
    report=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),scores=evaluate(json.loads(file.read_text())))
    Path('broader-summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))

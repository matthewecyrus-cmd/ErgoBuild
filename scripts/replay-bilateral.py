"""Reproduce held-out predictions from unlabeled traces. Run after bilateral.py."""
from pathlib import Path
import json,runpy,itertools,zipfile,glob
api=runpy.run_path(str(Path(__file__).with_name('bilateral-infer.py')))
def replay(tag):
    models,params=api['bundle'](tag)
    reverse=tag=='reverse'
    base=json.load(open('blend-predictions.json')) if reverse else json.load(open('locked-predictions.json'))['blend']
    pred=json.load(open(tag+'-predictions.json'))
    diffs=[];frames=set();trials=0
    for path in sorted(glob.glob('fresh-temporal-*.zip' if reverse else 'input[0-3].zip')):
        with zipfile.ZipFile(path) as z:
            rr=json.loads(z.read('temporal-predictions.json'))['rows']
        for _,rows in itertools.groupby(rr,lambda r:(r['subject'],r['task'],r['camera'])):
            rows=list(rows)
            trials+=1
            actual=api['correct'](rows,base,models,params)
            for i,v in actual.items():
                assert i not in frames and set(v)==set(pred[i])==set(base[i])
                frames.add(i)
                diffs.extend(abs(q-pred[i][k]) for k,q in v.items())
    assert frames==set(pred) and trials==24 and max(diffs)<1e-9
    print(tag,len(frames),len(diffs),max(diffs))
if __name__=='__main__':
    replay('reverse')
    replay('forward')

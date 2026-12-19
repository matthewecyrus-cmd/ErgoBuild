"""Post-hoc research check. Review cues are excluded from automatic coverage."""
from arm_support import *
from external_arm_score import metric,check,keys,reference
model=fit()
def summary(rows,p):
    out={}
    for k in keys:
        out[k]=metric(rows,p,k)
        check(rows,p,k,out[k])
    return out
pred=json.loads(Path('external-predictions.json').read_text())
diagnostic={};auto={};groups={'exact_length':[],'all_index_matched':[]}
log={}
for trial,record in pred.items():
    z=np.load('reference/'+trial+'.npz')
    data=np.load('research/'+trial+'.npz')
    result=screen(data['a'],data['b'],[r['left_revision'] for r in record['rows']],model)
    vals,_=reference(z['p'])
    log[trial]=dict(ratio=result['ratio'],review=result['review'],videoFrames=record['count'],referenceFrames=int(z['count']))
    assert int(z['count'])-record['count'] in (0,1) and len(vals)>=len(result['angles'])
    for j,(v,a) in enumerate(zip(vals,result['angles'])):
        i=f'{trial}-{j}'
        diagnostic[i]=a;auto[i]=result['automatic'][j]
        row=dict(id=i,expected={k:float(t) for k,t in zip(keys,v) if np.isfinite(t)})
        groups['all_index_matched'].append(row)
        if int(z['count'])==record['count']:groups['exact_length'].append(row)
out={'external':log,'comfi':{}}
for path in sorted(Path('independent/arms').glob('*.npz')):
    ratio=distance(signature(np.load(path)['tracks'],np.load(Path('independent/tracks')/path.name)['tracks']),model)
    out['comfi'][path.stem]=dict(review=bool(ratio>1),ratio=ratio)
for g,rows in groups.items():
    out[g]=dict(reviewCues=summary(rows,diagnostic),automatic=summary(rows,auto))
    print(g,out[g])
print('Review flags',sum(r['review'] for r in log.values()),sum(r['review'] for r in out['comfi'].values()))
Path('external-guard-results.json').write_text(json.dumps(out,indent=2,allow_nan=False))

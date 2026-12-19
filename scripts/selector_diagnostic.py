"""Evaluation only. Summarize best possible errors among fixed per-frame candidates."""
from pathlib import Path
import json
import math
import numpy as np
from arm_consensus import consensus,refine,estimate,local,projection,wrap
from external_arm_score import reference
from segment import labels


def candidates(a,b):
    first=estimate(a,b)
    second=refine(a,b,first)
    third=consensus(a,b,second)
    arms=[first[:,1:],second[:,1:],third[:,1:]]
    for j in (0,1):
        p=local(b[:,j,:8,3:6].astype(float),1)
        p[:,:,2]*=-1
        arms.append(labels(p,1)[:,:2])
    pts=np.concatenate((a[:,None,:8,:2],b[:,:,:8,:2]),axis=1).astype(float)
    bends=projection(local(pts,1))
    return [np.column_stack([q[:,k] for q in arms]+([bends] if k==0 else [])) for k in (0,1)],np.isfinite(first[:,1:])


def lower_bound(errors,n):
    m=math.ceil(n*.95)
    if len(errors)<m:
        return dict(feasibleCoverage=False)
    e=np.sort(errors)[:m]
    return dict(reference=n,available=len(errors),fewestAllowed=m,
                idealMAE=float(e.mean()),idealP90=float(e[math.ceil(.9*m)-1]),
                allCandidatesOver10=int((np.array(errors)>10).sum()))


def diagnose(root):
    output={}
    for path in sorted(Path(root).glob('PM_*.npz')):
        d=np.load(path)
        predictions,mask=candidates(d['a'],d['b'])
        ref=np.load(Path('reference')/path.name)
        y=reference(ref['p'])[0][:len(mask),1:]
        for group in (['exact','common'] if d['count']==ref['count'] else ['common']):
            for j,key in enumerate(['rightElbow','rightUpper']):
                row=output.setdefault(group,{}).setdefault(key,[[],0])
                valid=np.isfinite(y[:,j])
                row[1]+=int(valid.sum())
                keep=valid & mask[:,j]
                row[0].extend(np.nanmin(abs(wrap(predictions[j][keep]-y[keep,j,None])),axis=1))
    return {g:{k:lower_bound(*v) for k,v in rows.items()} for g,rows in output.items()}


if __name__=='__main__':
    report={str(c):diagnose(root) for c,root in [(17,'research'),(18,'alternate')]}
    print(report)
    Path('selector-diagnostic.json').write_text(json.dumps(report,indent=2,allow_nan=False))

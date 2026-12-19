"""Score each camera independently. Same participants and activity across views."""
from pathlib import Path
import numpy as np,json
from arm_support import review_estimates,fit,signature,distance
from arm_motion_review import estimate,visibility_warnings
from external_arm_score import keys,metric,check,reference
def score(root,model):
    expected='PM_000 PM_012 PM_023 PM_032 PM_039 PM_101 PM_109 PM_114 PM_122'.split()
    assert sorted(f.stem for f in Path(root).glob('*.npz'))==expected
    groups={'exact':[],'common':[]}
    predictions={'previous':{},'motion':{}}
    meta={}
    for name in expected:
        data=np.load(Path(root)/(name+'.npz'));a,b=data['a'],data['b']
        n=int(data['count'])
        assert np.array_equal(data['frames'],np.arange(0,n,3)) and len(a)==len(data['frames'])
        before=review_estimates(a,b);after=estimate(a,b)
        ratio=distance(signature(a,b),model)
        ref=np.load(Path('reference')/(name+'.npz'))
        count=int(ref['count'])
        assert abs(n-count)<=1
        y,_=reference(ref['p'])
        flags=visibility_warnings(b)
        meta[name]=dict(lowVisibility={k:int(flag.sum()) for k,flag in flags.items()},samples=len(b),frames=n,referenceFrames=count,review=bool(ratio>1),ratio=float(ratio))
        groups[name]=[]
        for j,(target,old,new) in enumerate(zip(y,before,after)):
            i=f'{name}-{j*3}'
            row=dict(id=i,expected={k:float(q) for k,q in zip(keys,target) if np.isfinite(q)})
            groups[name].append(row)
            groups['common'].append(row)
            if count==n:groups['exact'].append(row)
            for method,values in [('previous',old),('motion',new)]:
                predictions[method][i]={k:float(v) for k,v in zip(keys,values) if np.isfinite(v)}
    out={}
    for group,rows in groups.items():
        if not rows:continue
        out[group]={}
        for method,p in predictions.items():
            d={k:metric(rows,p,k) for k in keys}
            for k,m in d.items():check(rows,p,k,m)
            out[group][method]=d
            if group in ('exact','common'):print(root,group,len(rows),method,[(round(m['mae'],3),round(m['p90'],3),round(m['coverage'],3),m['finalPass']) for m in d.values()])
    return dict(trials=meta,metrics=out)
if __name__=='__main__':
    model=fit()
    out={str(cam):score(folder,model) for cam,folder in [(17,'research'),(18,'alternate')]}
    Path('arm-motion-review.json').write_text(json.dumps(out,indent=2,allow_nan=False))

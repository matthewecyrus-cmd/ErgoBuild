"""Score each camera independently. Same participants and activity across views."""
from pathlib import Path
import numpy as np,json
from occlusion_review import occlusion_screen
from arm_support import fit,signature,distance
from arm_motion_review import estimate,visibility_warnings
from external_arm_score import keys,metric,check,reference
def score(root,model,cam):
    expected='PM_000 PM_012 PM_023 PM_032 PM_039 PM_101 PM_109 PM_114 PM_122'.split()
    assert sorted(f.stem for f in Path(root).glob('*.npz'))==expected
    groups={'exact':[],'common':[]}
    predictions={'motionBase':{},'occlusion':{}}
    meta={}
    for name in expected:
        data=np.load(Path(root)/(name+'.npz'));a,b=data['a'],data['b']
        n=int(data['count'])
        assert np.array_equal(data['frames'],np.arange(0,n,3)) and len(a)==len(data['frames'])
        before=estimate(a,b)
        path=Path('contrast')/str(cam)/(name+'.npz')
        grids=None
        if path.exists():
            grid=np.load(path)
            assert int(grid['count'])==n
            grids=grid['grids']
        else:
            assert np.nanmedian(np.nanmean(b[:,:,0,5],1)-np.nanmean(b[:,:,1,5],1))>=-.15
        result=occlusion_screen(a,b,[dict.fromkeys(keys,0.) for _ in a],model,grids)
        assert result['review'] and not any(result['automatic'])
        after=np.array([[r.get(k,np.nan) for k in keys] for r in result['angles']])
        np.testing.assert_array_equal(np.isfinite(before),np.isfinite(after))
        np.testing.assert_array_equal(before[:,0],after[:,0])
        changes={k:int(np.sum(np.isfinite(x)&(x!=v))) for k,x,v in zip(keys,before.T,after.T)}
        ratio=distance(signature(a,b),model)
        ref=np.load(Path('reference')/(name+'.npz'))
        count=int(ref['count'])
        assert abs(n-count)<=1
        y,_=reference(ref['p'])
        flags=visibility_warnings(b)
        meta[name]=dict(changes=changes,lowVisibility={k:int(flag.sum()) for k,flag in flags.items()},samples=len(b),frames=n,referenceFrames=count,review=bool(ratio>1),ratio=float(ratio))
        groups[name]=[]
        for j,(target,old,new) in enumerate(zip(y,before,after)):
            i=f'{name}-{j*3}'
            row=dict(id=i,expected={k:float(q) for k,q in zip(keys,target) if np.isfinite(q)})
            groups[name].append(row)
            groups['common'].append(row)
            if count==n:groups['exact'].append(row)
            for method,values in [('motionBase',old),('occlusion',new)]:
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
    out={str(cam):score(folder,model,cam) for cam,folder in [(17,'research'),(18,'alternate')]}
    prior=json.loads(Path('arm-motion-review.json').read_text())
    for cam,data in out.items():
        for name,row in data['metrics'].items():
            assert row['motionBase']==prior[cam]['metrics'][name]['motion']
    Path('arm-occlusion.json').write_text(json.dumps(out,indent=2,allow_nan=False))

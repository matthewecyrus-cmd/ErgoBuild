"""Offline inference and scoring for separate single-camera trials."""
import base64,hashlib,io,itertools,json,runpy
from pathlib import Path
import joblib,numpy as np
here=Path(__file__).resolve().parent
b=runpy.run_path(str(here/'temporal-blend.py'))
f=runpy.run_path(str(here/'frozen-sequence-validation.py'))
keys=b['keys']
excluded=b['train']|b['test']
def read(p):return json.loads(Path(p).read_text())
def digest(raw):return hashlib.sha256(raw).hexdigest()
def network(rr,weights):
    values=[];groups=[]
    for key,group in itertools.groupby(rr,f['s'].group):
        trial=list(group)
        x,mask=b['features'](trial)
        groups.append((key,x,mask,None,None))
        values.append(x)
    assert len(groups)==6 and len(set(t[0] for t in groups))==6
    z=np.clip(np.nan_to_num((np.vstack(values)-weights['mu'])/weights['sd']),-4,4)
    ps=[b['forward'](z,[weights[f'seed{i}_{j}'] for j in range(6)])*weights['scale']+weights['center'] for i in range(3)]
    pred=np.mean(ps,0)
    start=0
    for _,xx,mask,_,_ in groups:
        q=pred[start:start+len(xx)]
        q[:]=np.array([np.convolve(np.pad(col,2,mode='edge'),[.08,.24,.36,.24,.08],'valid') for col in q.T]).T
        q[~mask]=np.nan
        start+=len(xx)
    pred[:,[0,1,2,3,6,7]]=np.clip(pred[:,[0,1,2,3,6,7]],0,180)
    return pred,groups
def smooth(a,d):
    from scipy.ndimage import gaussian_filter1d
    b=a.copy()
    start=0
    for r in d:
        end=start+len(r[1])
        for j in range(10):
            vals=a[start:end,j]
            for good,group in itertools.groupby(range(len(vals)),lambda i:np.isfinite(vals[i])):
                ix=list(group)
                if good:b[start+np.array(ix),j]=gaussian_filter1d(vals[ix],1,mode='nearest')
        start=end
    return b
def combine(rr,pr,weights):
    net,d=network(rr,weights)
    x=np.array([[pr.get(r['id'],{}).get(k,np.nan) for k in keys] for r in rr])
    candidate=.65*smooth(x,d)+.35*np.where(np.isfinite(net),net,x)
    candidate[:,2]=.65*x[:,2]+.35*np.where(np.isfinite(net[:,2]),net[:,2],x[:,2])
    candidate[:,3]=x[:,3]
    assert np.array_equal(np.isfinite(x),np.isfinite(candidate))
    return {r['id']:{k:float(v) for k,v in zip(keys,a) if np.isfinite(v)} for r,a in zip(rr,candidate)}
def main():
    raw=base64.b64decode((here.parent/'validation/temporal-weights.npz.b64').read_bytes())
    assert digest(raw)=='1e977a9640dce868d051aa373f0f669ae37d8e493dde495910d7ed306f06d25c'
    weights=dict(np.load(io.BytesIO(raw),allow_pickle=False))
    model=Path('eight/models.joblib')
    assert f['sha'](model)=='25061788a7264386f7c20344d6e2fd0dc2e7229fd6d699e5d96f54e2a2319549'
    regs=joblib.load(model)
    opts=read('eight/freeze.json')['choices']
    rows=[];refs=[];cohort=None;pred={};manifest=[]
    for i in range(4):
        path=Path('inputs')/f'blend-input-{i}'
        sel=read(path/'fresh-selection.json')
        rr,sub=f['read_rows'](path/'temporal-predictions.json')
        if cohort is None:cohort=sel['cohort']
        assert len(set(cohort))==len(cohort)==4 and not set(cohort)&excluded
        assert sel['cohort']==cohort and sub==cohort[i]==sel['subject'] and i==sel['rank'] and set(sel['excluded'])==excluded
        assert (path/'model-sha256.txt').read_bytes()==Path('eight/model-sha256.txt').read_bytes()
        assert {(r['task'],r['camera']) for r in rr}==set(itertools.product(['Lifting','Crouching','SideOverhead'],[0,2]))
        base={}
        for k in keys:f['merge'](base,f['predict'](f['examples'](rr,k,opts[k]),k,regs[k]))
        for n,p in {**f['baselines'](rr),'expanded':base,'blend':combine(rr,base,weights)}.items():
            f['merge'](pred.setdefault(n,{}),p)
        refs.append((rr,path/'temporal-reference.json'))
        manifest.append([sub,len(rr),f['sha'](path/'temporal-predictions.json')])
        rows.extend(rr)
    assert len(rows)==len({r['id'] for r in rows})
    f['dump']('locked-predictions.json',pred)
    labeled=[r for rr,path in refs for r in f['attach'](rr,path)]
    methods=f['summarize'](labeled,pred)
    report=dict(cohort=cohort,frames=len(rows),sources=manifest,weights=digest(raw),model=f['sha'](model),methods=methods,
        paired={k:f['s'].paired(labeled,pred['blend'],pred['expanded'],k) for k in keys})
    f['dump']('locked-results.json',report)
    print('COHORT',cohort,len(rows))
    for n,a in methods.items():
        for label,q in {'overall':a['overall'],**a['byTaskView']}.items():
            print('CHECK',n,label,np.mean([v['mae'] for v in q.values()]),np.mean([v['coverage'] for v in q.values()]),sum(v['finalPass'] for v in q.values()))
if __name__=='__main__':main()

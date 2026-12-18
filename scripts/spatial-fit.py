"""Development-only paired evaluation. Fit on 12 subjects, test on four, then swap."""
from pathlib import Path
import numpy as np,json,runpy,sys
from spatial import features,local
from scipy.ndimage import gaussian_filter1d
here=Path(__file__).resolve().parent
api=runpy.run_path(str(here/'bilateral.py'))
keys=api['keys']
def prep():
    assert Path("tracks/model.sha256").read_text().strip()=="5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"
    index=[]
    Path('features').mkdir(exist_ok=True)
    for g,rr,y in api['load_trials']():
        stem='-'.join(map(str,g))
        inputs=np.load('tracks/'+stem+'.npz',allow_pickle=False)
        assert np.array_equal(inputs['frames'],[r['frame'] for r in rr])
        assert [r['id'] for r in rr]==[stem+'-'+str(i) for i in inputs['frames']]
        tr=inputs['tracks']
        assert tr.shape==(len(rr),2,16,7)
        f=api['features'](rr)[0][:,:90].reshape(len(rr),9,10)
        for side in range(2):
            name="features/"+stem+"-"+str(side)+".npz"
            cols=[i^side for i in range(8)]+[8,9]
            prior=f[:,:,cols].copy()
            prior[:,:,9]*=1-2*side
            prior=prior.reshape(len(rr),-1)
            geo=features(tr,side)
            a=np.column_stack([geo,prior,local(prior,2)-prior,np.full(len(rr),side)]).astype('f')
            name='features/'+stem+'-'+str(side)+'.npz'
            np.savez(name,x=a,labels=y[:,cols].astype('f'),ids=[r['id'] for r in rr],valid=np.isfinite(tr[:,:,:,0]).any((1,2)))
            index.append((g[0],side,name))
    assert len(index)==192==len(set(r[-1] for r in index))
    Path('features/index.json').write_text(json.dumps(index))
def load(group):
    for sub,side,file in json.load(open('features/index.json')):
        if sub in group:
            with np.load(file,allow_pickle=False) as z:yield side,z['x'],z['labels'],z['ids'],z['valid']
def train(tag):
    held=api['test'] if tag=='reverse' else api['second']
    subjects=api['train']|api['test']|api['second']
    tr=list(load(subjects-held))
    assert len(tr)==144
    x=np.vstack([a for _,a,_,_,_ in tr]);y=np.vstack([a for _,_,a,_,_ in tr])
    del tr
    x[:,~np.isfinite(x).any(0)]=0
    mu=np.nanmean(x,0);sd=np.maximum(.005,np.nanstd(x,0))
    x=np.clip(np.nan_to_num((x-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    for seed in [201,202]:
        w=api['original']['fit'](x,(y-center)/scale,seed)
        np.savez('network-'+tag+str(seed)+'.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{i}':q for i,q in enumerate(w)})
        print('trained',tag,seed,flush=True)
def predict(a,models):
    results=[]
    for params in models:
        x=np.clip(np.nan_to_num((a-params['mu'])/params['sd']),-4,4)
        y=api['original']['forward'](x,[params[f'w{i}'] for i in range(6)])
        results.append(y*params['scale']+params['center'])
    y=gaussian_filter1d(np.mean(results,axis=0),.75,axis=0,mode='nearest')
    y[:,:4]=np.clip(y[:,:4],0,180);y[:,6:8]=np.clip(y[:,6:8],0,180)
    return y
def evaluate():
    predictions={};baseline={};refs={}
    for tag,held in [('forward',api['second']),('reverse',api['test'])]:
        base=json.load(open(tag+'-predictions.json'))
        assert not set(baseline)&set(base)
        baseline.update(base)
        models=[dict(np.load('network-'+tag+str(s)+'.npz')) for s in [201,202]]
        for side,a,y,ids,valid in load(held):
            z=predict(a,models)
            for i,values,target,good in zip(ids,z,y,valid):
                if not side:refs[i]={k:float(q) for k,q in zip(keys,target) if np.isfinite(q)}
                for j in (0,2,4,6):
                    k=keys[j+side]
                    if k in base[i] and good:predictions.setdefault(i,{})[k]=float(values[j])
    # Preserve the original coverage and the three passing channels.
    assert len(refs)==len(baseline)==21042
    rows=[{'id':i,'expected':v} for i,v in refs.items()]
    result={}
    for w in (0,.5,1):
        pred={i:{k:(1-w)*v+w*predictions.get(i,{}).get(k,v) if k not in ('leftElevation','trunkPitch','trunkSide') else v for k,v in vals.items()} for i,vals in baseline.items()}
        scores=api['report'](rows,baseline,pred)
        result[str(w)]={k:v['candidate'] for k,v in scores.items()}
        json.dump(pred,open('spatial-'+str(w)+'.json','w'),allow_nan=False)
    json.dump(result,open('spatial-results.json','w'),indent=2,allow_nan=False)
if __name__=='__main__':
    if sys.argv[1]=='prep':prep()
    elif sys.argv[1]=='score':evaluate()
    else:
        assert sys.argv[1] in ('forward','reverse')
        train(sys.argv[1])

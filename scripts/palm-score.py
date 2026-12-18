"""Score held-out runs against the same reference samples as the previous pipeline."""
from palm import *
import glob,zipfile,itertools
from spatial import features
module=runpy.run_path(str(here/'palm-fit.py'))
motion=runpy.run_path(str(here/'palm-motion.py'))
def replay():
    estimates={}
    for tag,subjects in [('forward',api['second']),('reverse',api['test'])]:
        models=module['bundle'](tag)
        extra=motion['models'](tag)
        pattern='input[0-3].zip' if tag=='forward' else 'fresh-temporal-*.zip'
        for path in sorted(glob.glob(pattern)):
            with zipfile.ZipFile(path) as z:
                rows=json.loads(z.read('temporal-predictions.json'))['rows']
            for group,items in itertools.groupby(rows,lambda r:(r['subject'],r['task'],r['camera'])):
                rr=list(items)
                assert group[0] in subjects and not any('expected' in r for r in rr)
                name='-'.join(map(str,group))
                a=np.load('arms/'+name+'.npz')
                b=np.load('tracks/'+name+'.npz')
                assert np.array_equal(a['frames'],b['frames']) and np.array_equal(a['frames'],[r['frame'] for r in rr])
                f=api['features'](rr)[0][:,:90].reshape(len(rr),9,10)
                for side in (0,1):
                    prior=f[:,:,[j^side for j in range(8)]+[8,9]].copy()
                    prior[:,:,9]*=1-2*side
                    prior=prior.reshape(len(rr),-1)
                    geo=features(b['tracks'],side)
                    old=np.column_stack([geo,prior,local(prior,2)-prior,np.full(len(rr),side)]).astype('f')
                    x=inputs(a['tracks'],b['tracks'],side,old)
                    assert np.array_equal(x,np.load('palmdata/'+name+'-'+str(side)+'.npy'),equal_nan=True)
                    t,n=module['predict'](x,models)
                    m=motion['predict'](motion['motion'](a['tracks'],b['tracks'],side,x),extra)
                    valid=np.isfinite(a['tracks'][:,[side,side+2,side+4],:]).all((1,2))
                    for r,y,z,h,ok in zip(rr,t,n,m,valid):
                        d=estimates.setdefault(r['id'],{})
                        if ok:d.update({keys[k+side]:[float(v),float(u),float(q)] for k,v,u,q in zip((0,4),y,z,h)})
    assert len(estimates)==21042
    Path('arm-estimates.json').write_text(json.dumps(estimates,allow_nan=False))
def report():
    estimates=json.load(open('arm-estimates.json'))
    base=json.load(open('replayed.json'))
    rows=[dict(id=r['id'],expected={k:float(q) for k,q in zip(keys,v) if np.isfinite(q)}) for g,rr,y in api['load_trials']() if g[0] not in api['train'] for r,v in zip(rr,y)]
    assert set(estimates)==set(base)=={r['id'] for r in rows}
    out={}
    for tag,w in [('baseline',(1,0,0)),('trees',(0,1,0)),('network',(0,0,1)),('equal',(1/3,1/3,1/3)),('half',(.5,.25,.25)),('direct',(0,.5,.5)),('motion',(0,0,0,1)),('bothNetworks',(0,0,.5,.5)),('all',(.25,)*4)]:
        w=(*w,0) if len(w)==3 else w
        pred={i:{k:float(np.clip(np.dot(w,[v,*estimates[i][k]]),0 if k.endswith('Elbow') else -180,180)) if k in estimates[i] else v for k,v in a.items()} for i,a in base.items()}
        m={k:api['score'](rows,pred,k) for k in keys[:2]+keys[4:6]}
        print(tag,[(round(q['mae'],3),round(q['p90'],3),round(q['bandAgreement'],3)) for q in m.values()],flush=True)
        out[tag]=m
    json.dump(out,open('palm-ablation.json','w'),indent=2)
if __name__=='__main__':replay();report()

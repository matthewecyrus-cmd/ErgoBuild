"""Exploratory two-fold evaluation. Run from the directory with 16 input ZIPs
and the two pre-existing held-out prediction files. See RTMW3D_VALIDATION.md.
"""
import numpy as np, json,runpy,zipfile,glob,itertools,joblib
from pathlib import Path
from sklearn.linear_model import Ridge
from scipy.ndimage import maximum_filter1d, minimum_filter1d, gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from concurrent.futures import ThreadPoolExecutor
here=Path(__file__).resolve().parent
original=runpy.run_path(str(here/'temporal-blend.py'))
features,keys,train,test=[original[k] for k in ('features','keys','train','test')]
second={'4509','4612','4665','4687'}
score=runpy.run_path(str(here/'holdout-rtmw3d-learn.py'))['metrics']
def load_trials():
 for path in sorted(glob.glob('RTMW3D-temporal-*.zip')+glob.glob('fresh-temporal-*.zip')+glob.glob('input[0-3].zip')):
    with zipfile.ZipFile(path) as z:
        rows=json.loads(z.read('temporal-predictions.json'))['rows']
        ref=json.loads(z.read('temporal-reference.json'))
        for group,rr in itertools.groupby(rows,lambda r:(r['subject'],r['task'],r['camera'])):
            rr=list(rr)
            yield group,rr,np.array([[ref[r['id']].get(k,np.nan) for k in keys] for r in rr])
def build(a,side,j):
    # Channel order is limb-relative. Keep both sides distinct.
    order=[i^side for i in range(8)]+[8,9]
    v=a[:,:,order].copy()
    if side:v[:,:,9]*=-1
    x=v[:,:,j];mate=v[:,:,j+1]
    ctx=v[:,[0,1,3,6],:].reshape(len(a),-1)
    chunks=[x,mate,x-mate,ctx,np.full((len(a),1),side)]
    for lag in (2,5,10):
        l,r=[x[np.clip(np.arange(len(a))+k,0,len(a)-1)] for k in (-lag,lag)]
        chunks.extend([(l+r)/2,r-l])
    for values in [x,mate]:
        levels=np.ma.median(np.ma.masked_invalid(values),axis=0).filled(np.nan)
        chunks.append(values-levels)
        for q in (10,90):
            level=np.array([np.percentile(c[np.isfinite(c)],q) if np.isfinite(c).any() else np.nan for c in values.T])
            chunks.append(values-level)
    return np.hstack(chunks).astype('f')
def regressors(x,j):
    side=j%2 if j<8 else 0
    v=x[:,[k^side if k<8 else k for k in range(10)]].copy()
    v[:,9]*=1-2*side
    center=v[:,j-side]
    cols=[v/90, (center[:,None]-np.array([15,40,70,100,125])).clip(0)/60]
    for w in [9,41]:
        h=maximum_filter1d(center,w);l=minimum_filter1d(center,w)
        cols.extend([np.stack([h-center,l-center],1)/60])
    return np.column_stack(cols)

def run(trials,fit,held,base,tag):
    assert fit.isdisjoint(held) and (fit|held)==(test|second)
    tr=[t for t in trials if t[0][0] in train|fit]
    te=[t for t in trials if t[0][0] in held]
    assert len(tr)==72 and len(te)==24
    baseline=base
    def model(j):
        xs=[];ys=[]
        for _,rr,y,a in tr:
            for side in [0,1]:
                xs.append(build(a,side,j));ys.append(y[:,j+side])
        x=np.vstack(xs);y=np.hstack(ys);ok=np.isfinite(y)
        reg=HistGradientBoostingRegressor(max_iter=145,max_leaf_nodes=23,learning_rate=.085,min_samples_leaf=50,l2_regularization=14,early_stopping=False,random_state=42)
        reg.fit(x[ok],y[ok])
        joblib.dump(reg,tag+str(j)+'.joblib',compress=3)
        pred={}
        for _,rr,_,a in te:
            for side in [0,1]:
                z=gaussian_filter1d(reg.predict(build(a,side,j)),.85,mode='nearest')
                for r,v in zip(rr,z):
                    k=keys[j+side]
                    if k in baseline.get(r['id'],{}):pred.setdefault(r['id'],{})[k]=float(np.clip(v,-180 if j==4 else 0,180))
        return pred
    out={i:dict(v) for i,v in baseline.items()}
    with ThreadPoolExecutor(4) as pool:
        for p in pool.map(model,[2,4,6,0]):
            for i,v in p.items():out[i].update(v)
    pooled=out
    p=base
    new=base
    a=[];b=[];rows=[];targets=[]
    for g,rr,y,_ in trials:
        if g[0] in train:continue
        x=np.array([[p[r['id']].get(k,np.nan) for k in keys] for r in rr])
        if g[0] in fit:
            a.append(x);b.append(y)
        else:
            targets.append((rr,x))
            rows.extend([dict(id=r['id'],expected={k:float(v) for k,v in zip(keys,label) if np.isfinite(v)}) for r,label in zip(rr,y)])
    params={}
    for j in [5,7]:
        u=np.vstack([regressors(np.nan_to_num(x),j) for x in a])
        e=np.vstack(b)[:,j]-np.vstack(a)[:,j]
        valid=np.isfinite(e)
        reg=Ridge(alpha=500).fit(u[valid],e[valid])
        params[keys[j]]=[reg.intercept_,*reg.coef_]
    out={}
    for rr,x in targets:
        z=np.array([[pooled[r['id']].get(k,np.nan) for k in keys] for r in rr])
        w=np.array([.5,.5,.5,1,.5,.5,0,.5,0,0])
        blend=x+(z-x)*w
        for j in [5,7]:
            coef=params[keys[j]]
            correction=coef[0]+regressors(np.nan_to_num(x),j)@coef[1:]
            blend[:,j]+=np.clip(correction,-10,10)
        for r,v in zip(rr,blend):
            out[r['id']]={k:float(q) for k,q in zip(keys,v) if np.isfinite(q)}
            assert set(out[r['id']])==set(new[r['id']])

    json.dump(params,open(tag+'-params.json','w'))
    json.dump(out,open(tag+'-predictions.json','w'))
    return rows,out

def report(rows,base,out):
    summary={}
    for tag in ['','Crouching','Lifting','SideOverhead']+[t+'-'+c for t in ['Crouching','Lifting','SideOverhead'] for c in ['0','2']]+sorted(test|second):
        subset=[r for r in rows if tag in r['id']]
        if not subset:continue
        result={}
        for n,pr in [('baseline',base),('candidate',out)]:
            m={k:score(subset,pr,k) for k in keys}
            result[n]=m
            print(tag,n,round(np.mean([v['mae'] for v in m.values()]),3),np.round([v['mae'] for v in m.values()],2),sum(v['finalPass'] for v in m.values()),flush=True)
        summary[tag or 'overall']=result
    return summary

if __name__=='__main__':
    trials=[(g,r,y,features(r)[0][:,:90].reshape(len(r),9,10)) for g,r,y in load_trials()]
    assert len(trials)==len(set(t[0] for t in trials))==96
    assert {t[0][0] for t in trials}==train|test|second
    base={**json.load(open('blend-predictions.json')),**json.load(open('locked-predictions.json'))['blend']}
    output={};both=[];joined={}
    for fit,held,tag in [(second,test,'reverse'),(test,second,'forward')]:
        rows,out=run(trials,fit,held,base,tag)
        output[tag]=report(rows,base,out)
        joined.update(out);both.extend(rows)
    assert len(both)==len(set(r['id'] for r in both))==21042
    output['combined']=report(both,base,joined)
    json.dump(output,open('bilateral-results.json','w'),indent=2,allow_nan=False)

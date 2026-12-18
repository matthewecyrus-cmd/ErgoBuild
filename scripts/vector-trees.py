"""Estimate limb angles from tracked vectors and visibility without task, subject or view IDs."""
import runpy,sys,json,numpy as np,joblib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
s=runpy.run_path(str(Path(__file__).with_name('spatial-fit.py')))
api=s['api']; keys=api['keys']
def select(x,j):
    # Two sets of 74 features, one for pixels and one for world landmarks.
    limb=14 if j==2 else 3
    local=list(range(limb,limb+11))+list(range(0,3))+list(range(47,74))
    ix=[i+off for off in (0,74) for i in local]
    short=[i+off for off in (0,74) for i in local[:14]]
    take=list(range(16))+[32+i for i in ix]+[32+148*h+i for h in (1,2,3) for i in short]+[920+10*h+i for h in range(9) for i in [j,j+1,8]]+[1100]
    return x[:,take]
def run(tag):
    held=api['test'] if tag=='reverse' else api['second']
    tr=list(s['load']((api['train']|api['test']|api['second'])-held))
    te=list(s['load'](held))
    assert len(tr)==144 and len(te)==48
    def one(j):
        x=np.vstack([select(a,j) for _,a,_,_,_ in tr])
        y=np.hstack([q[:,j] for _,_,q,_,_ in tr])
        valid=np.isfinite(y)
        est=HistGradientBoostingRegressor(max_iter=155,learning_rate=.085,max_leaf_nodes=27,min_samples_leaf=45,l2_regularization=10,random_state=45,early_stopping=False)
        est.fit(x[valid],y[valid])
        joblib.dump(est,f'vector-{tag}-{j}.joblib',compress=3)
        result={}
        for side,a,_,ids,mask in te:
            z=gaussian_filter1d(est.predict(select(a,j)),.7,mode='nearest')
            for i,q,ok in zip(ids,z,mask):
                if ok:result.setdefault(i,{})[keys[j+side]]=float(np.clip(q,-180 if j==4 else 0,180))
        print('fit',tag,j,flush=True)
        return result
    out={}
    with ThreadPoolExecutor(3) as pool:
        for pred in pool.map(one,[0,2,4,6]):
            for i,v in pred.items():out.setdefault(i,{}).update(v)
    json.dump(out,open('vector-'+tag+'.json','w'),allow_nan=False)
if __name__=='__main__':
    for tag in ('forward','reverse'):run(tag)

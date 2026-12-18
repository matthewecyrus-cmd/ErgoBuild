"""Preserve passed channels and use corrections derived solely from the fit group."""
import json,numpy as np,runpy,itertools
from pathlib import Path
api=runpy.run_path(str(Path(__file__).with_name('bilateral.py')))
keys=api['keys']
def correct(x,z,t,correction):
    # Individual estimates are in the same convention as the original pipeline.
    y=x.copy()
    y[:,:2]=.5*(z[:,:2]+t[:,:2])
    y[:,2]=(x[:,2]+z[:,2]+t[:,2])/3
    y[:,3]=t[:,3]
    y[:,4:6]=(x[:,4:6]+z[:,4:6]+t[:,4:6])/3
    y[:,7]=(2*x[:,7]+z[:,7]+t[:,7])/4
    y[:,5]+=2*correction[:,0]/3
    y[:,7]+=correction[:,1]/2
    y[:,7]=np.clip(y[:,7],0,180)
    return y
def adjust(x,params):
    return np.column_stack([np.clip(c[0]+api['regressors'](np.nan_to_num(x),j)@c[1:],-10,10) for j in (5,7) for c in [params[keys[j]]]])
def matrix(p,rr):
    return np.array([[p.get(r['id'],{}).get(k,np.nan) for k in keys] for r in rr])
def main():
    base={};pred={};rows=[]
    net=json.load(open('spatial-1.json'))
    for tag,held,b in [('forward',api['second'],json.load(open('locked-predictions.json'))['blend']),('reverse',api['test'],json.load(open('blend-predictions.json')))]:
        old=json.load(open(tag+'-predictions.json'))
        params=json.load(open(tag+'-params.json'))
        tree=json.load(open('vector-'+tag+'.json'))
        for g,rr,target in api['load_trials']():
            if g[0] not in held:continue
            pre=matrix(b,rr)
            x=matrix(old,rr);z=matrix(net,rr);t=matrix(tree,rr)
            t=np.where(np.isfinite(t),t,x)
            y=correct(x,z,t,adjust(pre,params))
            y=np.where(np.isfinite(x),y,np.nan)
            assert np.array_equal(np.isfinite(x),np.isfinite(y))
            for r,a,v in zip(rr,target,y):
                i=r['id']
                rows.append(dict(id=i,expected={k:float(q) for k,q in zip(keys,a) if np.isfinite(q)}))
                pred[i]={k:float(q) for k,q in zip(keys,v) if np.isfinite(q)}
                base[i]=old[i]
    assert len(pred)==len(rows)==21042
    json.dump(pred,open('joint-policy-predictions.json','w'),allow_nan=False)
    json.dump(api['report'](rows,base,pred),open('joint-policy-results.json','w'),indent=2,allow_nan=False)
if __name__=='__main__':main()

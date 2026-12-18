from palm import *
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter1d
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

def fit(x,y,seed):
    rng=np.random.default_rng(seed)
    size=[x.shape[1],192,80,2]
    p=[]
    for a,b in zip(size,size[1:]):
        p.extend([(rng.normal(size=(a,b))*(1.5/a)**.5).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(q) for q in p];v=[q.copy() for q in m]
    t=0
    for epoch in range(32):
        lr=.0015*(1+np.cos(epoch*np.pi/32))/2+.00008
        for ids in np.array_split(rng.permutation(len(x)),145):
            t+=1
            a=x[ids]
            b=np.maximum(a@p[0]+p[1],0)
            mask=(rng.random(b.shape,dtype='f')>.1).astype('f')/.9
            b*=mask
            c=np.maximum(b@p[2]+p[3],0)
            e=np.nan_to_num(c@p[4]+p[5]-y[ids])
            h=e/np.sqrt(.012+e*e)/len(ids)
            j=(h@p[4].T)*(c>0)
            k=(j@p[2].T)*(b>0)*mask
            grads=[a.T@k,k.sum(0),b.T@j,j.sum(0),c.T@h,h.sum(0)]
            for i,g in enumerate(grads):
                m[i]*=.9;m[i]+=.1*g
                v[i]*=.999;v[i]+=.001*g*g
                p[i]-=lr*(m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-7)+.01*p[i])
    return p
def tree_inputs(x):
    return np.column_stack([x[:,:156],x[:,-271:-91],x[:,-91::2],x[:,-1]])
def train(data,tag):
    held=api['second'] if tag=='forward' else api['test']
    tr=[v for v in data if v[0] not in held]
    assert len(tr)==144 and len(set(r[0] for r in tr))==12
    a=np.vstack([v[2] for v in tr]);y=np.vstack([v[3] for v in tr])
    def tree(j):
        ok=np.isfinite(y[:,j])
        reg=HistGradientBoostingRegressor(max_iter=175,max_leaf_nodes=31,learning_rate=.08,min_samples_leaf=40,l2_regularization=10,random_state=42,early_stopping=False)
        reg.fit(tree_inputs(a[ok]),y[ok,j])
        joblib.dump(reg,f'palm-{tag}-{j}.joblib',compress=3)
        print(tag,'tree',j,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(tree,[0,1]))
    a[:,~np.isfinite(a).any(0)]=0
    mu=np.nanmean(a,0);sd=np.maximum(.005,np.nanstd(a,0))
    x=np.clip(np.nan_to_num((a-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    for seed in [54,55]:
        w=fit(x,(y-center)/scale,seed)
        np.savez(f'palm-{tag}-{seed}.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{i}':q for i,q in enumerate(w)})
        print(tag,'net',seed,flush=True)
def bundle(tag):
    return ([joblib.load(f'palm-{tag}-{j}.joblib') for j in range(2)],
            [dict(np.load(f'palm-{tag}-{seed}.npz',allow_pickle=False)) for seed in [54,55]])
def predict(x,bundle):
    trees,nets=bundle
    t=np.column_stack([reg.predict(tree_inputs(x)) for reg in trees])
    nn=[]
    for p in nets:
        z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
        nn.append(api['original']['forward'](z,[p[f'w{i}'] for i in range(6)])*p['scale']+p['center'])
    return gaussian_filter1d(t,.7,axis=0,mode='nearest'),gaussian_filter1d(np.mean(nn,0),.7,axis=0,mode='nearest')
if __name__=='__main__':
    data=list(load())
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda tag:train(data,tag),['forward','reverse']))

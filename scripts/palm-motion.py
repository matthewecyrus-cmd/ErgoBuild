"""Normalize projected segments using only frames from the same recording."""
from palm import *
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter1d
module=runpy.run_path(str(here/'palm-fit.py'))
def motion(a,b,side,x):
    g=x[:,:144]
    h=a[:,8+side*21:29+side*21,:2].astype(float)
    pos=local(a[:,[j^side for j in range(8)],:2].astype(float),.65)
    s,o,e,_,w,_,l,r=pos.transpose(1,0,2)
    c=(s+o-l-r)/2
    scale=max(stats(norm(c),90)[0],1)
    signals=[]
    for v in (e-s,w-e,w-s,s-o,c,l-r,e-l,w-l,h[:,9]-h[:,0],h[:,17]-h[:,5],w-o,h[:,9]-e):
        length=norm(v)
        q=length/np.maximum(stats(length,97),1)
        signals.extend([unit(v),q,np.sqrt(np.maximum(0,1-q*q)),(length-stats(length))/scale])
    for v in [e-s,w-e,w-s]:
        for ax in [c,s-o,l-r]:
            signals.extend([dot(unit(v),unit(ax)),angles(v,ax)])
    for j in range(2):
        p=b[:,j,:8,3:6][:,[i^side for i in range(8)]]
        u=p[:,2]-p[:,0];f=p[:,4]-p[:,2]
        for v in (u,f,u+f):
            signals.extend([unit(v),angles(v,p[:,0]-p[:,1]),angles(v,p[:,6]-p[:,0])])
    hand=local((h[:,[0,4,5,8,9,12,13,16,17,20]]-w[:,None,:])/scale,.9)
    signals.append(hand.reshape(len(a),-1))
    z=local(np.column_stack([g,*signals]),.6)
    delta=z-stats(z)
    return np.column_stack([z,delta,local(z,2.5)-z,np.gradient(local(z,1.8),axis=0),x[:,-271:]]).astype('f')
def dataset():
    for sub,side,path in json.load(open('features/index.json')):
        name=Path(path).stem.rsplit('-',1)[0]
        a=np.load('arms/'+name+'.npz')['tracks']
        b=np.load('tracks/'+name+'.npz')['tracks']
        data=np.load(path)
        x=motion(a,b,side,inputs(a,b,side,data['x']))
        yield sub,side,x,data['labels'][:,[0,4]],data['ids']
def train(tag):
    held=api['second'] if tag=='forward' else api['test']
    tr=[r for r in d if r[0] not in held]
    assert len(tr)==144
    a=np.vstack([v[2] for v in tr]);y=np.vstack([v[3] for v in tr])
    a[:,~np.isfinite(a).any(0)]=0
    mu=np.nanmean(a,0);sd=np.maximum(.005,np.nanstd(a,0))
    x=np.clip(np.nan_to_num((a-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    def run(seed):
        w=module['fit'](x,(y-center)/scale,seed)
        np.savez(f'motion-{tag}-{seed}.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{i}':q for i,q in enumerate(w)})
        print(tag,seed,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,[63,64]))
def models(tag):
    return [dict(np.load(f'motion-{tag}-{seed}.npz')) for seed in (63,64)]
def predict(x,nets):
    nn=[]
    for p in nets:
        z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
        nn.append(api['original']['forward'](z,[p[f'w{i}'] for i in range(6)])*p['scale']+p['center'])
    return gaussian_filter1d(np.mean(nn,0),.7,axis=0,mode='nearest')
if __name__=='__main__':
    d=list(dataset())
    with ThreadPoolExecutor(2) as pool:list(pool.map(train,['forward','reverse']))

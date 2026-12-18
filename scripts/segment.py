"""Single-view arm direction estimation from a whole trial of 2D keypoints."""
from palm import *
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter1d
def design(a,side):
    a=a.astype(float)
    p=a[:,[j^side for j in range(8)]+list(range(8+21*side,29+21*side))+list(range(8+21*(1-side),29+21*(1-side)))]
    q=local(p[:,:,:2],.6)
    hip=q[:,6:8].mean(1)
    height=max(stats(norm(q[:,:2].mean(1)-hip),90)[0],1)
    q=(q-hip[:,None,:])*[1-2*side,1]/height
    s,o,e,oe,w,ow,l,r=q[:,:8].transpose(1,0,2)
    kn=q[:,[13,17,21,25]].mean(1)
    okn=q[:,[34,38,42,46]].mean(1)
    v=e-s;f=w-e;t=(s+o)/2;u=s-o
    h=q[:,8:29]
    z=[q[:,:8].reshape(len(a),-1),p[:,[0,1,2,3,4,5,6,7,8,13,17,21,25],2]]
    for d in (v,f,w-s,oe-o,ow-oe,ow-o,t,u,l-r,e-l,w-l,w-ow,e-oe,kn-w,okn-ow,h[:,5]-h[:,17],kn-e,kn-s,e-o,w-o,s-l,o-r):
        length=norm(d)
        ratio=length/np.maximum(.02,stats(length,97))
        z.extend([d,length,unit(d),ratio,np.sqrt(np.maximum(0,1-ratio**2))])
    for b,c in [(v,f),(v,-t),(f,-t),(v,u),(f,u),(w-s,-t),(v,kn-e),(f,kn-w),(t,u),(l-r,u),(v,oe-o),(f,ow-oe)]:
        z.extend([angles(b,c),dot(unit(b),unit(c)),unit(b)[:,0]*unit(c)[:,1]-unit(b)[:,1]*unit(c)[:,0]])
    z.extend([(h-w[:,None,:]).reshape(len(a),-1),(q[:,[29,34,38,42,46]]-ow[:,None,:]).reshape(len(a),-1)])
    x=np.column_stack(z)
    # Shared representation, limb in positive x for upright frontal recordings.
    return np.column_stack([x,local(x,2)-x,np.gradient(local(x,1.2),axis=0),np.full(len(x),side)]).astype('f')
def labels(p,side):
    s,o,e,oe,w,ow,l,r=p[:,[j^side for j in range(8)]].transpose(1,0,2)
    down=unit(l+r-s-o);out=s-o;out=unit(out-down*dot(out,down)[:,None])
    fw=np.cross(out,down)*(1-2*side)
    def express(v):return np.column_stack([dot(unit(v),axis) for axis in (out,down,fw)])
    u=express(e-s);f=express(w-e)
    elev=angles(e-s,down)
    pitch=np.degrees(np.arctan2(u[:,2],u[:,1]))
    pitch[np.linalg.norm(u[:,1:],axis=1)<.15]=np.nan
    return np.column_stack([angles(u,f),pitch,u,f,express(w-s),elev]).astype('f')
def fit(x,y,seed):
    rng=np.random.default_rng(seed)
    size=[x.shape[1],192,96,y.shape[1]]
    p=[]
    for a,b in zip(size,size[1:]):
        p.extend([(rng.normal(size=(a,b))*(1.5/a)**.5).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(q) for q in p];v=[q.copy() for q in m]
    t=0
    for epoch in range(36):
        lr=.0015*(1+np.cos(epoch*np.pi/36))/2+.00008
        for ids in np.array_split(rng.permutation(len(x)),145):
            t+=1
            a=x[ids]
            b=np.maximum(a@p[0]+p[1],0)
            mask=(rng.random(b.shape,dtype='f')>.1).astype('f')/.9
            b*=mask
            c=np.maximum(b@p[2]+p[3],0)
            e=np.nan_to_num(c@p[4]+p[5]-y[ids])
            h=e/np.sqrt(.008+e*e)/len(ids)
            h[:,:2]*=4
            j=(h@p[4].T)*(c>0)
            k=(j@p[2].T)*(b>0)*mask
            grads=[a.T@k,k.sum(0),b.T@j,j.sum(0),c.T@h,h.sum(0)]
            for i,g in enumerate(grads):
                m[i]*=.9;m[i]+=.1*g
                v[i]*=.999;v[i]+=.001*g*g
                p[i]-=lr*(m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-7)+.01*p[i])
    return p
def train(tag,data):
    held=api['second'] if tag=='forward' else api['test']
    tr=[row for row in data if row[0] not in held]
    assert not held.intersection(r[0] for r in tr)
    a=np.vstack([r[1] for r in tr]);y=np.vstack([r[2] for r in tr])
    mu=np.nanmean(a,0);sd=np.maximum(.005,np.nanstd(a,0))
    x=np.clip(np.nan_to_num((a-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    def run(seed):
        w=fit(x,(y-center)/scale,seed)
        np.savez(f'segment-{tag}-{seed}.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{i}':q for i,q in enumerate(w)})
        print(tag,seed,len(x),flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,[70,71]))
def dataset():
    for path in sorted(Path('arms').glob('*.npz')):
        p=np.load('geometry/'+path.stem.rsplit('-',1)[0]+'.npz')['points']
        a=np.load(path)['tracks']
        assert len(a)==len(p)
        for side in (0,1):
            yield path.stem.split('-')[0],design(a,side),labels(p,side)
if __name__=='__main__':
    data=list(dataset())
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda tag:train(tag,data),['forward','reverse']))

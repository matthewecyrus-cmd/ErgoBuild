from segment import *
def features(a,b,side):
    mp=b[:,:,[j^side for j in range(16)]]
    avg=np.ma.mean(np.ma.masked_invalid(mp.astype(float)),1).filled(np.nan)
    pix=avg[:,:,:2]
    scale=max(stats(norm(pix[:,:2].mean(1)-pix[:,10:12].mean(1)),90)[0],1)
    z=[]
    q=a[:,[j^side for j in range(8)],:2]
    h=a[:,8+21*side:29+21*side,:2]
    sign=1-2*side
    def mirror(v):return v*[sign,1]
    hip=q[:,6:8].mean(1)
    # Foot and torso motion constrain the body's orientation and depth.
    z.extend([mirror((pix[:,8:]-hip[:,None,:])/scale).reshape(len(a),-1),mirror((pix[:,:8]-q)/scale).reshape(len(a),-1)])
    for p in [avg[:,:,:3],avg[:,:,3:6]]:
        p=(p-p[:,6:8].mean(1)[:,None,:])*[sign,1,1]
        s,o,e,oe,w,ow,l,r=p[:,:8].transpose(1,0,2)
        down=unit(-s-o)
        out=unit(s-o-down*dot(s-o,down)[:,None])
        fw=unit(np.cross(out,down))
        v=e-s;f=w-e
        for d in (v,f,w-s,s-o,l-r,oe-o,ow-oe,p[:,14]-p[:,12],p[:,10]-p[:,11],s+o):
            z.append(unit(d))
        for d in (v,f,w-s):
            z.extend([dot(unit(d),ax) for ax in (down,out,fw)])
        z.extend([angles(v,f),angles(v,down),angles(f,down),angles(v,s-o),angles(w-s,down)])
    s,o,e,oe,w,ow,l,r=mirror((q-hip[:,None])/scale).transpose(1,0,2)
    kn=mirror((h[:,[5,9,13,17]].mean(1)-hip)/scale)
    hn=mirror((h-h[:,:1])/scale)
    for d in (e-s,w-e,w-s,oe-o,ow-oe,ow-o,s+o,s-o,l-r,w-ow,e-oe,w-o,e-o,kn-e,kn-w,kn-s,hn[:,5]-hn[:,17],hn[:,9],hn[:,4]-hn[:,9]):
        z.extend([d,norm(d),unit(d)])
    for v,f in [(e-s,w-e),(e-s,-s-o),(w-e,-s-o),(e-s,kn-e),(w-e,kn-w),(e-s,s-o),(w-e,s-o),(w-s,s-o),(e-s,oe-o),(w-e,ow-oe)]:
        z.extend([angles(v,f),dot(unit(v),unit(f)),unit(v)[:,0]*unit(f)[:,1]-unit(v)[:,1]*unit(f)[:,0]])
    z.extend([hn[:,[1,4,5,8,9,12,13,16,17,20]].reshape(len(a),-1),a[:,[side,side+2,side+4,side+6],2],avg[:,:8,6]])
    z=local(np.column_stack(z),.75)
    return np.column_stack([z,np.gradient(local(z,1.4),axis=0),local(z,2.8)-z,np.full(len(z),side)]).astype('f')
def getdata():
    for path in sorted(Path('arms').glob('*.npz')):
        p=np.load('geometry/'+path.stem.rsplit('-',1)[0]+'.npz')['points']
        a=np.load(path)['tracks'];b=np.load('tracks/'+path.name)['tracks']
        assert len(a)==len(p)==len(b)
        for side in (0,1):
            yield path.stem.split('-')[0],features(a,b,side),labels(p,side)
def fit(x,y,seed):
    rng=np.random.default_rng(seed)
    size=[x.shape[1],160,96,y.shape[1]]
    p=[]
    for a,b in zip(size,size[1:]):
        p.extend([(rng.normal(size=(a,b))*(1.5/a)**.5).astype('f'),np.zeros(b,'f')])
    m=[np.zeros_like(q) for q in p];v=[q.copy() for q in m]
    t=0
    for epoch in range(30):
        lr=.0015*(1+np.cos(epoch*np.pi/30))/2+.00008
        for ids in np.array_split(rng.permutation(len(x)),100):
            t+=1
            a=x[ids]
            b=np.maximum(a@p[0]+p[1],0)
            mask=(rng.random(b.shape,dtype='f')>.1).astype('f')/.9
            b*=mask
            c=np.maximum(b@p[2]+p[3],0)
            e=np.nan_to_num(c@p[4]+p[5]-y[ids])
            h=e/np.sqrt(.008+e*e)/len(ids)
            h[:,:2]*=7;h[:,2:]*=3
            j=(h@p[4].T)*(c>0)
            k=(j@p[2].T)*(b>0)*mask
            grads=[a.T@k,k.sum(0),b.T@j,j.sum(0),c.T@h,h.sum(0)]
            for i,g in enumerate(grads):
                m[i]*=.9;m[i]+=.1*g
                v[i]*=.999;v[i]+=.001*g*g
                p[i]-=lr*(m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-7)+.01*p[i])
    return p
def train(tag,data):
    held=api['second'] if tag=='forward' else api['test'] if tag=='reverse' else {tag}
    tr=[row for row in data if row[0] not in held]
    assert not held.intersection(r[0] for r in tr)
    a=np.vstack([r[1] for r in tr]);y=np.vstack([r[2] for r in tr])
    mu=np.nanmean(a,0);sd=np.maximum(.005,np.nanstd(a,0))
    x=np.clip(np.nan_to_num((a-mu)/sd),-4,4)
    center=np.nanmean(y,0);scale=np.nanstd(y,0)
    def run(seed):
        w=fit(x,(y-center)/scale,seed)
        np.savez(f'limb-{tag}-{seed}.npz',mu=mu,sd=sd,center=center,scale=scale,**{f'w{i}':q for i,q in enumerate(w)})
        print(tag,seed,len(x),flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(run,[70,71]))
if __name__=='__main__':
    import sys
    data=list(getdata())
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda tag:train(tag,data),sys.argv[1:]))

"""Predict arm angles from one camera, with training people separated by recording owner."""
from segment import *
from limb import features
from sklearn.ensemble import HistGradientBoostingRegressor
from spatial import features as spatial_features
import joblib,sys
def make(a,b,side):
    z=local(geom(a,b,side),.65)
    h=features(a,b,side);h=h[:,:(h.shape[1]-1)//3]
    mp=spatial_features(b,side)[:,32:180]
    return np.column_stack([z,h[:,:120],mp[:,::2],np.gradient(local(z[:,:50],1.5),axis=0),np.full(len(a),side)]).astype('f')
def data(root,training):
    for path in sorted((Path(root)/'arms').glob('*.npz')):
        name=path.stem
        a=np.load(path);b=np.load(Path(root)/'tracks'/path.name)
        assert np.array_equal(a['frames'],b['frames'])
        if training:p=np.load('geometry/'+name.rsplit('-',1)[0]+'.npz')['points']
        for side in (0,1):
            x=make(a['tracks'],b['tracks'],side)
            y=labels(p,side)[:,:2] if training else None
            yield name.split('-')[0],x,y,side,[name+'-'+str(i) for i in a['frames']]
def fit(tag,records):
    tr=[row for row in records if row[0]!=tag]
    assert len({r[0] for r in tr})==(16 if tag=='all' else 15)
    x=np.vstack([r[1] for r in tr]);y=np.vstack([r[2] for r in tr])
    def model(j):
        ok=np.isfinite(y[:,j])
        reg=HistGradientBoostingRegressor(max_iter=190,max_leaf_nodes=31,learning_rate=.08,min_samples_leaf=35,l2_regularization=12,early_stopping=False,random_state=42)
        reg.fit(x[ok],y[ok,j])
        joblib.dump(reg,f'armtree-{tag}-{j}.joblib',compress=3)
        print(tag,j,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(model,[0,1]))
def infer(root,mode):
    result={};nets={}
    for sub,x,_,side,ids in data(root,False):
        if mode=='all':
            assert sub in ('4801','4827')
            tag=mode
        else:
            if sub not in api['test']|api['second']:continue
            tag=sub
        if tag not in nets:nets[tag]=[joblib.load(f'armtree-{tag}-{j}.joblib') for j in range(2)]
        y=gaussian_filter1d(np.column_stack([reg.predict(x) for reg in nets[tag]]),.75,axis=0,mode='nearest')
        for i,v in zip(ids,y):
            row=result.setdefault(i,{})
            row[keys[side]]=float(v[0])
            if side:row[keys[5]]=float(v[1])
    Path('armtree-'+mode+'.json').write_text(json.dumps(result,allow_nan=False))
if __name__=='__main__':
    tr=list(data('.',True))
    if sys.argv[1]=='all':
        fit('all',tr)
        infer('independent','all')
    else:
        with ThreadPoolExecutor(2) as pool:list(pool.map(lambda tag:fit(tag,tr),sorted(api['test']|api['second'])))
        infer('.','loo')

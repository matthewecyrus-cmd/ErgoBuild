"""Offline, one recording per inference call. No activity or participant metadata."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from frozen_view_predict import compact_arm,limb,sequence_arm,seq,lim,load_models,infer
from single_arm_review import predict,KEYS
from expanded_review import choose,fit
from expanded_eval import GROUPS
import reach_arm


def networks():
    nets={}
    for name,tag,seeds in [('seqarm','broader',(78,79)),('limb','broader',(70,71)),
                           ('compact','broader',(87,88)),('reach','reach',(87,88))]:
        stem='compact' if name=='reach' else name
        nets[name]=[dict(np.load(f'{stem}-{tag}-{seed}.npz')) for seed in seeds]
    return nets


def direct(x,nets):
    pred=[]
    for p in nets:
        z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
        pred.append(compact_arm.api['original']['forward'](z,[p[f'w{i}'] for i in range(6)])*p['scale']+p['center'])
    return gaussian_filter1d(np.mean(pred,0),.55,axis=0,mode='nearest')


def components(a,b,nets):
    values=np.empty((len(a),3,5))
    reach=np.empty((len(a),3))
    for side in (0,1):
        s=seq(sequence_arm.rep(a,b,side),nets['seqarm'])
        l=lim(limb.features(a,b,side),nets['limb'])
        c=direct(compact_arm.representation(a,b,side),nets['compact'])
        r=direct(reach_arm.features(a,b,side),nets['reach'])
        for j in range(side+1):
            values[:,side+j]=np.column_stack((s[:,j::2],l[:,j::2],c[:,j]))
            reach[:,side+j]=r[:,j]
    return values,reach


def blend(values,reach,tracks):
    base=predict(values,tracks,'motion')
    if not np.isfinite(reach).all():
        raise ValueError('Invalid reach output')
    # Drop the highest elbow estimate, then average the other three. Keep directions
    # and share the existing compact pitch weight between both direct models.
    elbow=np.sort(np.concatenate((values[:,:2,::2],reach[:,:2,None]),2),axis=2)
    pitch=values.copy()
    pitch[:,2,4]=(pitch[:,2,4]+reach[:,2])/2
    rows=predict(pitch,tracks,'motion')
    for j,r in enumerate(rows):
        for k,name in enumerate(KEYS[:2]):
            r[name]=float(elbow[j,k,:3].mean())
    return base,rows


def cautious(values,reach,rows):
    """Limit abstention separately per elbow to 5% of each recording."""
    estimates=np.concatenate((values[:,:2,::2],reach[:,:2,None]),axis=2)
    spread=gaussian_filter1d(estimates.std(2),2,axis=0)
    motion=gaussian_filter1d(abs(np.gradient(estimates.mean(2),axis=0)),3,axis=0)
    risk=spread+motion
    limit=np.sort(risk,axis=0)[len(rows)-1-len(rows)//20]
    result=[dict(r) for r in rows]
    for j,key in enumerate(KEYS[:2]):
        for i in np.flatnonzero(risk[:,j]>limit[j]):
            del result[i][key]
    return result


def run():
    nets=networks()
    original=load_models()
    model=fit()
    output={}
    Path('motion-components').mkdir(exist_ok=True)
    for group in GROUPS:
        output[group]={}
        for name in sorted(json.loads(Path(f'frozen-{group}.json').read_text())):
            root=Path('independent' if group=='control' else 'frozen-'+name.rsplit('-',1)[0])
            for d in ('arms','tracks'):
                assert (root/d/'model.sha256').read_bytes()==Path(d,'model.sha256').read_bytes()
            a,b=(np.load(root/d/(name+'.npz')) for d in ('arms','tracks'))
            assert np.array_equal(a['frames'],b['frames'])
            assert np.array_equal(b['frames'],np.arange(0,int(b['count']),4))
            aa,bb=a['tracks'],b['tracks']
            source,ratio=choose(aa,bb,model)
            values,reach=components(aa,bb,nets)
            np.savez('motion-components/'+name+'.npz',values=values,reach=reach)
            base,mixed=blend(values,reach,bb)
            output[group][name]=dict(count=int(b['count']),ratio=ratio,broader=base,
                reach=mixed,cautious=cautious(values,reach,mixed),review=infer(aa,bb,original) if source=='previous' else mixed)
    path=Path('broader-out.json')
    path.write_text(json.dumps(output,sort_keys=True,allow_nan=False))
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    run()

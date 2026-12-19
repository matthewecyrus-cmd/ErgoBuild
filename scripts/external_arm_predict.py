"""Frozen COMFI models on unrelated Camera17 tracks. Never opens new references."""
import hashlib,joblib,json,math,runpy
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import arm_axis,arm_trees,compact_arm,limb,sequence_arm
from segment import labels,api,keys
here=Path(__file__).resolve().parent
def script(name):return runpy.run_path(str(here/(name+'.py')))
seq=script('seqarm-replay');lim=script('limb-replay');fuse=script('arm-predict')['fuse']
trials='PM_000 PM_012 PM_023 PM_032 PM_039 PM_101 PM_109 PM_114 PM_122'.split()
def files():
    return [f'{model}-all-{seed}.npz' for model,seeds in sets.items() for seed in seeds]+[f'armtree-all-{i}.joblib' for i in range(2)]
sets={'seqarm':[78,79],'limb':[70,71],'compact':[87,88],'axis':[93,94]}
def bundle():
    nets={model:[dict(np.load(f'{model}-all-{seed}.npz')) for seed in seeds] for model,seeds in sets.items()}
    nets['trees']=[joblib.load(f'armtree-all-{i}.joblib') for i in range(2)]
    return nets
def simple(x,nets):
    pred=[]
    for p in nets:
        z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
        pred.append(api['original']['forward'](z,[p[f'w{i}'] for i in range(6)])*p['scale']+p['center'])
    return gaussian_filter1d(np.mean(pred,0),.55,axis=0,mode='nearest')
def predict(a,b,nets):
    out=[{n:{} for n in ('frozen','left_revision','minus_one','range_experiment','raw')} for _ in a]
    p=np.ma.mean(np.ma.masked_invalid(b[:,:,:8,3:6].astype(float)),axis=1).filled(np.nan)
    p[:,:,2]*=-1
    for side in (0,1):
        s=seq['predict'](sequence_arm.rep(a,b,side),nets['seqarm'])
        l=lim['predict'](limb.features(a,b,side),nets['limb'])
        c=simple(compact_arm.representation(a,b,side),nets['compact'])
        u=simple(arm_axis.make(a,b,side),nets['axis'])
        tr=gaussian_filter1d(nets['trees'][1].predict(arm_trees.make(a,b,side)),.75,mode='nearest')
        s,l,c,u=[v.astype(float) for v in (s,l,c,u)]
        raw=labels(p,side)
        for i,row in enumerate(out):
            for j in ([0,1] if side else [0]):
                k=keys[4*j+side]
                if np.isfinite(raw[i,j]):row['raw'][k]=float(raw[i,j])
                if not np.isfinite(a[i,[side,side+2,side+4]]).all():continue
                v=fuse(k,s[i,j::2],l[i,j::2],[c[i,j]])
                rev=v
                if k=='leftElbow':
                    x=(s[i,0]+c[i,0]+u[i,0])/3
                    rev=float(np.clip(x+math.tanh((x-65)/10),0,180))
                if j==0:
                    alt=exp=float(np.clip((s[i,0]+l[i,0]+c[i,0])/3-1,0,180))
                else:
                    alt=(s[i,3]+l[i,3])/2
                    x=(alt+c[i,1]+tr[i]+u[i,1])/4
                    exp=float(np.clip(x+4*(math.exp(-((x-10)/25)**2)+math.exp(-((x-90)/25)**2)-math.exp(-((x-55)/12)**2)),-180,180))
                for n,y in zip(('frozen','left_revision','minus_one','range_experiment'),(v,rev,alt,exp)):
                    if math.isfinite(y):row[n][k]=float(y)
    return out
def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()
if __name__=='__main__':
    nets=bundle();out={}
    for t in trials:
        data=np.load('research/'+t+'.npz')
        assert np.array_equal(data['frames'],np.arange(0,int(data['count']),3))
        assert len(data['a'])==len(data['b'])==len(data['frames'])
        out[t]=dict(count=int(data['count']),rows=predict(data['a'],data['b'],nets))
    f='external-predictions.json'
    Path(f).write_text(json.dumps(out,allow_nan=False,sort_keys=True))
    Path('external-lock.json').write_text(json.dumps({p:digest(p) for p in files()+[f]},indent=2))

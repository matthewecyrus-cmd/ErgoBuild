"""Compare a trial-local motion model with the broader training replay."""
import hashlib
import json
from pathlib import Path
import numpy as np
from trajectory_arm import infer
from single_arm_review import KEYS
from broader_review import blend, cautious
from expanded_eval import GROUPS
from score_single_review import score


def combine(values,reach,motion,tracks):
    if motion.shape!=reach.shape or not np.isfinite(motion).all():
        raise ValueError('Invalid trajectory estimates')
    # Share the direct reach channel across both models. No trial labels.
    direct=(motion+reach)/2
    _,mixed=blend(values,direct,tracks)
    return cautious(values,direct,mixed)


def right_elbow_adjustment(confidence, pitch):
    """Bound the development correction for raised arms in one 10 Hz clip."""
    from scipy.ndimage import gaussian_filter1d
    confidence = np.asarray(confidence, dtype=float)
    pitch = np.asarray(pitch, dtype=float)
    if confidence.ndim != 1 or confidence.shape != pitch.shape or not len(pitch):
        raise ValueError("Expected aligned one-dimensional inputs")
    if not np.isfinite(confidence).all() or not np.isfinite(pitch).all():
        raise ValueError("Invalid confidence or pitch")
    # Low elbow confidence during arm elevation was associated with excess
    # flexion. These coefficients were selected on the development recordings.
    strength = np.clip(pitch / 75.0, 0.0, 1.0)
    filtered = gaussian_filter1d(confidence, 1.5)
    return strength * np.clip(12.0 * (filtered - 0.8), -6.0, 2.0)


def robust(values,reach,motion,ratio,a,prior):
    """Exploratory range compensation and trimmed pitch. One recording at 10 Hz."""
    from scipy.ndimage import gaussian_filter1d as smooth
    x=np.concatenate((values,reach[:,:,None],motion[:,:,None]),axis=2)
    if not np.isfinite(x).all() or not np.isfinite(ratio):
        raise ValueError('Invalid estimates')
    if len(x)<2 or len(a)!=len(x) or prior.shape!=(len(x),2) or not np.isfinite(prior).all() or not np.isfinite(a[:,:8]).all():
        raise ValueError('Missing or misaligned arm input')
    estimates=x.mean(2)
    risk=smooth(abs(np.gradient(estimates,axis=0)),3,axis=0)+smooth(x.std(2),2,axis=0)
    ordered=np.sort(x,axis=2)
    pitch=ordered[:,2,2:6].mean(1)
    span=np.ptp(np.percentile(values[:,:2].mean(2),[10,90],axis=0),axis=0)
    outside=np.clip((ratio-1)*2,0,1)
    quiet=np.clip((40-span)/12,0,1)*outside
    low=ordered[:,:2,:3].mean(2)
    # Shrink noisy excursions on nearly stationary limbs, restore damped peaks
    # during larger movements. The gain varies continuously with observed span.
    gain=1+.12*np.clip((span-35)/15,0,1)-.65*quiet
    center=low.mean(0)
    angles=center+(low-center)*gain-7*quiet
    width=np.median(a[:,0,0]-a[:,1,0])
    torso=np.median(np.linalg.norm(a[:,:2,:2].mean(1)-a[:,6:8,:2].mean(1),axis=1))
    rear=np.clip(.5-width/max(1,torso),0,1)*outside
    angles-=rear*2
    # Development calibration chosen after exploratory comparisons. These
    # coefficients require evaluation on new people before any deployment.
    direct=np.concatenate((values[:,:2,::2],((reach+motion)/2)[:,:2,None]),axis=2)
    mix=np.sort(direct,axis=2)[:,:,:3].mean(2)
    if quiet[1]<.5:
        angles[:,1]=angles[:,1]*rear+mix[:,1]*(1-rear)
    angles[:,0]-=np.clip(.08*(angles[:,0]-55),-1.5,2)
    angles[:,1]+=np.clip(.08*(angles[:,1]-55),-2,3)*(1-rear)*outside-2*(1-outside)-rear
    # Combine with the 120-recording fit, then restore transient motion.
    angles+=(prior-angles)*.25*(1-quiet)
    angles+=.5*(angles-smooth(angles,1.5,axis=0,mode="nearest"))
    confidence=a[:,[2,3],2]+a[:,[4,5],2]
    risk[:,:2]=(smooth(abs(np.gradient(angles,axis=0)),2,axis=0)
                +smooth(x[:,:2].std(2),2,axis=0)
                +smooth(abs(angles-prior),1,axis=0)
                +smooth((2-confidence)*15,2,axis=0))
    keep=risk<=np.sort(risk,axis=0)[len(x)-1-len(x)//20]
    # Apply after the existing coverage decision so every mask stays fixed.
    angles[:,1] += right_elbow_adjustment(a[:,3,2], values[:,2].mean(axis=1))
    result=np.column_stack((angles,pitch))
    return [{key:float(v) for key,v,k in zip(KEYS,row,valid) if k}
            for row,valid in zip(result,keep)]


def generate():
    nets=[dict(np.load(f'compact-trajectory-{seed}.npz')) for seed in (87,88)]
    data=json.loads(Path('broader-out.json').read_text())
    previous=json.loads(Path('expanded-out.json').read_text())
    for group in GROUPS:
        for name,r in data[group].items():
            root=Path('independent' if group=='control' else 'frozen-'+name.rsplit('-',1)[0])
            with np.load(root/'arms'/(name+'.npz')) as a, np.load(root/'tracks'/(name+'.npz')) as b:
                np.testing.assert_array_equal(a['frames'],b['frames'])
                np.testing.assert_array_equal(a['frames'],np.arange(0,r['count'],4))
                motion=infer(a['tracks'],nets)
                with np.load('motion-components/'+name+'.npz') as z:
                    mixed=combine(z['values'],z['reach'],motion,b['tracks'])
                    previous_trial=previous[group][name]
                    if previous_trial['count']!=r['count']:
                        raise ValueError(name)
                    prior=np.array([[row[k] for k in KEYS[:2]] for row in previous_trial['rows']])
                    r['robust']=robust(z['values'],z['reach'],motion,r['ratio'],a['tracks'],prior)
            r['trajectory']=[dict(zip(KEYS,row.tolist())) for row in motion]
            r['mixed']=mixed
            r['routed']=r['review'] if r['ratio']<=1 else mixed
    Path('trajectory-out.json').write_text(json.dumps(data,sort_keys=True,allow_nan=False))


def evaluate():
    file=Path('trajectory-out.json')
    report=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),groups={})
    data=json.loads(file.read_text())
    for group in GROUPS:
        trials=data[group]
        expected=json.loads(Path('frozen-'+group+'.json').read_text())
        if len(trials)!=12 or trials.keys()!=expected.keys():
            raise ValueError('Incomplete evaluation')
        sets={}
        preds={m:{} for m in ('broader','reach','review','cautious','trajectory','mixed','routed','robust')}
        for name,r in trials.items():
            folder='frozen-references' if group=='activities' else '17272089170'
            ref=json.loads(Path(folder,name.rsplit('-',1)[0]+'.json').read_text())
            if ref['count']!=r['count'] or any(len(r[m])!=len(ref['angles']) for m in preds):
                raise ValueError(name)
            for i,y in enumerate(ref['angles']):
                key=f'{name}-{i}'
                for m,p in preds.items():
                    p[key]=r[m][i]
                for subset in ('overall',name.split('-')[1],name):
                    sets.setdefault(subset,[]).append(dict(id=key,expected=y))
        out={}
        for m,p in preds.items():
            results={k:{angle:score(rows,p,angle) for angle in KEYS} for k,rows in sets.items()}
            passed=[n for n in trials if all(v['finalPass'] for v in results[n].values())]
            out[m]=dict(passed=passed,metrics={k:r for k,r in results.items() if m=='robust' or k not in trials})
            print(group,m,len(passed),[(round(v['mae'],2),round(v['p90'],2),v['finalPass']) for v in results['overall'].values()])
        report['groups'][group]=out
    Path('trajectory-summary.json').write_text(json.dumps(report,allow_nan=False,indent=2))


if __name__=='__main__':
    generate()
    evaluate()

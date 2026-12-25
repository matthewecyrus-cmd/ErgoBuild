"""Read-only posture-band outcome audit of frozen COMFI predictions.

No fitting, camera fusion, video downloads, new models, or new accuracy gates.
The 4 composite base components are defined by the app's scoring cutoffs,
before adjustments for shoulder elevation/abduction, wrist crossing, trunk
side/twist, weight bearing etc. These are not final RULA/REBA scores. In
particular neck, wrist, force/load, coupling, duration and support are not
validated by these reference data.

Input: downloaded independent-blend-report artifact and its four matching
temporal-reference files. A separate 2-subject holdout contains 5
independent base arm prediction streams; evaluate those without their
historical cross-camera fusion for contrast. Results are descriptive, not
an independent new evaluation after any subsequent model selection.
"""
import json, math, os
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path(os.environ.get("ERGO_AUDIT_INPUT_DIR", "."))
def read(p):return json.loads((ROOT/p).read_text())
def val(d,k):
    x=d.get(k)
    return float(x) if x is not None and math.isfinite(x) else np.nan
def needed(d,*keys):
    return [val(d,k) for k in keys]
def finite_calc(d,keys,fn):
    v=needed(d,*keys)
    return float(fn(v)) if np.isfinite(v).all() else np.nan
def upper(x):return 1 if x<=20 else 2 if x<=45 else 3 if x<=90 else 4
def lower(x):return 1 if 60<=x<=100 else 2
def knee(x):return 0 if x<=30 else 1 if x<=60 else 2
def trunk(x):return 1 if x<=5 else 2 if x<=20 else 3 if x<=60 else 4
def incline(p):
    # Angle between the unit spine and upright: vertical projection is
    # cos(sagittal pitch)*cos(lateral tilt) in reference's own convention.
    return np.degrees(np.arccos(np.clip(np.cos(np.radians(p[0]))*np.cos(np.radians(p[1])),-1,1)))
# Names, extraction, base band, threshold for elevated component.
REGIONS={
 'upper_arm_max': (lambda d:finite_calc(d,['leftElevation','rightElevation'],max),upper,3),
 'lower_arm_mean': (lambda d:finite_calc(d,['leftElbow','rightElbow'],lambda p:np.mean(np.abs(p))),lower,2),
 'trunk_inclination':(lambda d:finite_calc(d,['trunkPitch','trunkSide'],incline),trunk,3),
 'knee_flexion_max':(lambda d:finite_calc(d,['leftKnee','rightKnee'],max),knee,1),
 'left_elbow':(lambda d:val(d,'leftElbow'),lower,2),
 'right_elbow':(lambda d:val(d,'rightElbow'),lower,2),
 'left_upper_elevation':(lambda d:val(d,'leftElevation'),upper,3),
 'right_upper_elevation':(lambda d:val(d,'rightElevation'),upper,3),
 'left_knee':(lambda d:val(d,'leftKnee'),knee,1),
 'right_knee':(lambda d:val(d,'rightKnee'),knee,1)
}
def div(num,den):return float(num/den) if den else None
def band_array(x,fn):return np.array([fn(v) if np.isfinite(v) else np.nan for v in x],float)
def calc(ref,pred,threshold):
    good_ref=np.isfinite(ref);good_pred=np.isfinite(pred);pair=good_ref&good_pred
    a=ref[pair];b=pred[pair]
    possible=int(good_ref.sum());observed=int(pair.sum())
    cm={}
    categories=sorted(set(a)|set(b))
    for v in categories:
        cm[str(int(v))]={str(int(w)):int(np.sum((a==v)&(b==w))) for w in categories}
    high=good_ref&(ref>=threshold)
    detected=high&good_pred&(pred>=threshold)
    miss=high&good_pred&(pred<threshold)
    missing=high&~good_pred
    low=good_ref&(ref<threshold)
    false_alarm=low&good_pred&(pred>=threshold)
    kappa=None
    if observed and len(categories)>1:
        # Linear weighted kappa; unweighted binary case equivalent to Cohen's.
        # Category-distance weighting is calculated using numeric scores
        # directly. This protects against a missing intermediate category.
        m=np.array([[np.sum((a==v)&(b==w)) for w in categories] for v in categories],float)
        w=np.abs(np.array(categories)[:,None]-np.array(categories)[None,:])
        expected=np.outer(m.sum(1),m.sum(0))/observed
        if (expected*w).sum()>0:kappa=1-float((m*w).sum()/(expected*w).sum())
    return {
        'reference':possible,'available':observed,'coverage':div(observed,possible),
        'agreement':div(int((a==b).sum()),observed),
        'under_band_fraction':div(int((b<a).sum()),observed),
        'over_band_fraction':div(int((b>a).sum()),observed),
        'linear_weighted_kappa':kappa,'confusion':cm,
        'elevated_threshold':threshold,'reference_elevated':int(high.sum()),
        'detected_elevated':int(detected.sum()),'missed_elevated_scored':int(miss.sum()),
        'elevated_missing':int(missing.sum()),
        'elevated_detection_all_reference':div(int(detected.sum()),int(high.sum())),
        'elevated_detection_scored_only':div(int(detected.sum()),int((high&good_pred).sum())),
        'reference_lower':int(low.sum()),
        'false_elevated_scored':int(false_alarm.sum()),
        'false_elevated_rate_scored_lower':div(int(false_alarm.sum()),int((low&good_pred).sum()))
    }
def evaluate(ref,pred,definitions):
    if set(ref)!=set(pred):raise ValueError(f'Unaligned IDs {len(ref)} {len(pred)} {len(set(ref)^set(pred))}')
    ids=list(sorted(ref));groups=defaultdict(list)
    for i,k in enumerate(ids):
        subject,task,cam,frame=k.split('-')
        for group in ['overall',task,subject,cam,'-'.join((subject,task,cam))]:groups[group].append(i)
    out={g:{} for g in groups};peaks={}
    for name,(get,band,th) in definitions.items():
        refb=band_array(np.array([get(ref[k]) for k in ids]),band)
        predb=band_array(np.array([get(pred[k]) for k in ids]),band)
        for g,ix in groups.items():out[g][name]=calc(refb[ix],predb[ix],th)
        pp=[]
        for g,ix in groups.items():
            if g.count('-')!=2:continue
            a,b=refb[ix],predb[ix]
            if not np.isfinite(a).any():continue
            aa=float(np.nanmax(a));bb=float(np.nanmax(b)) if np.isfinite(b).any() else None
            pp.append(dict(recording=g,ref_peak=aa,pred_peak=bb,coverage=float(np.isfinite(b).mean()),
              ref_elevated_fraction=float(np.mean(a>=th)),
              predicted_elevated_fraction_scored=div(int(np.sum(b>=th)),int(np.isfinite(b).sum()))))
        peaks[name]={'recordings':len(pp),'complete_recordings':sum(x['coverage']==1 for x in pp),
          'peak_equal':sum(x['pred_peak']==x['ref_peak'] for x in pp),
          'peak_under':sum(x['pred_peak'] is not None and x['pred_peak']<x['ref_peak'] for x in pp),
          'peak_over':sum(x['pred_peak'] is not None and x['pred_peak']>x['ref_peak'] for x in pp),
          'peak_missing':sum(x['pred_peak'] is None for x in pp),'rows':pp}
    return {'groups':out,'peaks':peaks}
def refs_locked():
    refs={}
    for a in (17233121497,17233517117,17235696055,17232347221):
        r=read(f'{a}/temporal-reference.json')
        assert not (refs.keys()&r.keys())
        refs.update(r)
    assert len(refs)==10072
    return refs
def arm_holdout():
    refs={}
    for p in (ROOT/'independent-reference').glob('*.json'):
        o=json.loads(p.read_text())
        assert len(o['angles'])==math.ceil(o['count']/4)
        for cam in (0,2):
            for i,d in enumerate(o['angles']):
                refs[f'{p.stem}-{cam}-{i*4}']=d
    assert len(refs)==5454
    models={}
    for kind in ['seqarm','limb','compact','celbow','delbow']:
        p=read(f'17704960786/{kind}-all.json')
        # Each array is from a single-camera method's frozen heads; average
        # within a recording, across same-view heads ONLY, not across cameras.
        models[kind]={k:{a:float(np.mean(v)) for a,v in d.items() if len(v) and np.isfinite(v).all()} for k,d in p.items()}
    definitions={k:v for k,v in REGIONS.items() if k in ('lower_arm_mean','left_elbow','right_elbow')}
    return {name:evaluate(refs,p,definitions) for name,p in models.items()}
if __name__=='__main__':
    refs=refs_locked(); preds=read('17234629522/locked-predictions.json')
    result={'locked_cohort':{'subjects':['4509','4612','4665','4687'],'observations':len(refs),'records':24,'scope':'frozen single-camera research predictions; 10 Hz sampled video views; incomplete posture variables, no whole-assessment claims',
        'methods':{k:evaluate(refs,p,REGIONS) for k,p in preds.items()}},
        'arm_only_holdout':{'subjects':['4801','4827'],'observations':5454,'records':12,'scope':'same-view frozen arm-only components; exclude prior cross-camera ensemble',
        'methods':arm_holdout()}}
    (ROOT/'posture-outcome-audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for cohort,co in result.items():
        print(cohort,co['observations'])
        for m,d in co['methods'].items():
            print(m)
            for region,stat in d['groups']['overall'].items():
                if region not in ('upper_arm_max','lower_arm_mean','trunk_inclination','knee_flexion_max','left_elbow','right_elbow'):continue
                pk=d['peaks'][region]
                print(region, 'coverage agree kappa elevated recall missed/missing', *(round(stat[k]*100,1) if stat[k] is not None else None for k in ['coverage','agreement']), round(stat['linear_weighted_kappa'],3) if stat['linear_weighted_kappa'] is not None else None,stat['reference_elevated'], round(stat['elevated_detection_all_reference']*100,1) if stat['elevated_detection_all_reference'] is not None else None, stat['missed_elevated_scored'],stat['elevated_missing'],'peak match/under',pk['peak_equal'],pk['peak_under'])

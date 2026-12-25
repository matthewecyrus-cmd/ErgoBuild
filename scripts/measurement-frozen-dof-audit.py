"""Re-score frozen elbow/knee candidates against actual COMFI anatomical DOFs.
Two diagnostic target definitions, no fitting, no new inference.
"""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
IDS=(17233121497,17233517117,17235696055,17232347221)
FIELDS={'leftElbow':'Left_Elbow_Flexion_Extension','rightElbow':'Right_Elbow_Flexion_Extension','leftKnee':'Left_Knee_Flexion_Extension','rightKnee':'Right_Knee_Flexion_Extension'}
def score(r,p,joint):
    r=np.array(r,dtype=float);p=np.array(p,dtype=float)
    known=np.isfinite(r);good=known&np.isfinite(p)
    def band(a):
        return np.where((a>=60)&(a<=100),1,2) if 'Elbow' in joint else np.where(a>60,3,np.where(a>30,2,1))
    rb,pb=band(r),band(p);e=np.sort(abs(p[good]-r[good]));high=known&(rb>1);low=known&(rb==1)
    def pct(n,d):return float(100*n/d) if d else None
    return {'reference_count':int(known.sum()),'scored':int(good.sum()),'mae':float(e.mean()),'p90':float(e[math.ceil(.9*len(e))-1]),
        'agreement_pct_all':pct((good&(rb==pb)).sum(),known.sum()),
        'elevated_recall_pct':pct((high&good&(pb>1)).sum(),high.sum()),
        'false_elevated_pct':pct((low&good&(pb>1)).sum(),(low&good).sum()),
        'underclass_count':int((good&(pb<rb)).sum()),'reference_elevated_count':int(high.sum())}
def main():
    ap=argparse.ArgumentParser()
    for x in ('artifacts','dof','out'):ap.add_argument('--'+x,type=Path,required=True)
    a=ap.parse_args()
    manifest=json.loads((a.dof/'manifest.json').read_text())
    ref={}
    for i in IDS:
        v=json.loads((a.artifacts/str(i)/'temporal-reference.json').read_text());assert not v.keys()&ref.keys();ref.update(v)
    preds=json.loads((a.artifacts/'17234629522'/'locked-predictions.json').read_text())
    for m in ('full_base','expanded','blend'):assert set(preds[m])==set(ref)
    dof={}
    for key,m in manifest.items():
        assert m['row_count_matches']
        v=list(csv.DictReader((a.dof/(key+'.csv')).read_text(encoding='utf-8-sig').splitlines()))
        assert len(v)==m['native_video_count'];dof[key]=v
    anatomical={}
    for id in ref:
        s,t,c,f=id.split('-');row=dof[f'{s}-{t}'][int(f)]
        anatomical[id]={k:abs(math.degrees(float(row[v+'[rad]']))) for k,v in FIELDS.items()}
    assert len(anatomical)==len(ref)==10072
    def group(ids):
        result={}
        for key in FIELDS:
            p=[preds['blend' if 'Elbow' in key else 'expanded'][id].get(key) for id in ids]
            g=[ref[id][key] for id in ids];r=[anatomical[id][key] for id in ids]
            result[key]={'frozen_vs_geometry':score(g,p,key),'frozen_vs_dof':score(r,p,key),'geometry_vs_dof':score(r,g,key)}
        return result
    report={'scope':'Frozen per-joint router (blend elbows, expanded knees), separately compared against archived geometric joint-center targets and aligned COMFI anatomical model DOF magnitude. Component categories only; no RULA/REBA complete-score ground truth. Same retrospective subjects used in previous routing selection; no new model or training.','frames':len(ref),'all':group(list(ref)),'by_task':{t:group([id for id in ref if id.split('-')[1]==t]) for t in ('Crouching','Lifting','SideOverhead')}}
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['all'],indent=2))
if __name__=='__main__':main()

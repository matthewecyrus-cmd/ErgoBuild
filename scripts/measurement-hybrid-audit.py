"""Replay fixed, reference-independent policies against the actual frozen heads.
No fitting or threshold search; subject breakdown is retrospective, not new holdout.
"""
import argparse,csv,json,math,hashlib
from pathlib import Path
import numpy as np
from measurement_hybrid import personalized,hybrid
from measurement_release_gate import JOINTS,STREAM,angle,category,evaluate
CHAINS={'leftElbow':(0,2,4),'rightElbow':(1,3,5)}
POLICIES=('blend','residual','blend_risk_or','residual_risk_or')
def summary(j,rows):
    result=evaluate(j,rows)
    for key in ('baseline','candidate'):
        high=sum(r[key+'_category'] is not None and r[key+'_category']>1 for r in rows)
        true=sum(r[key+'_category'] is not None and r[key+'_category']>1 and category(j,r['reference_deg'])>1 for r in rows)
        result[key]['elevated_precision_pct']=100*true/high if high else None
    return result
def main():
    ap=argparse.ArgumentParser()
    for x in ('artifacts','out'):ap.add_argument('--'+x,type=Path,required=True)
    a=ap.parse_args();root=a.artifacts/'dof';manifest=json.loads((root/'manifest.json').read_text())
    path=a.artifacts/'17234629522'/'locked-predictions.json';p=json.loads(path.read_text())
    rows={pol:[] for pol in POLICIES};ids=set();anchor_report={}
    for key,m in sorted(manifest.items()):
        data=(root/(key+'.csv')).read_bytes()
        if hashlib.sha256(data).hexdigest()!=m['sha256'] or not m['row_count_matches']:raise ValueError('reference mismatch')
        ref=list(csv.DictReader(data.decode('utf-8-sig').splitlines()));n=m['native_video_count'];assert len(ref)==n
        for cam in (0,2):
            rec=f'{key}-{cam}';z=np.load(a.artifacts/'17259429570'/(rec+'.npz'));frames=z['frames'];assert int(z['count'])==n and np.array_equal(frames,np.arange(0,n,4))
            fids=[f'{rec}-{f}' for f in frames];ids.update(fids)
            t=z['tracks'][:,0];anchor_report[rec]={}
            for j in JOINTS:
                side='Left' if j.startswith('left') else 'Right';seg='Elbow' if j in CHAINS else 'Knee'
                target=[abs(math.degrees(float(ref[f][f'{side}_{seg}_Flexion_Extension[rad]']))) for f in frames]
                backbone='blend' if j in CHAINS else 'expanded'
                orig=np.array([angle(p[backbone][fid].get(j)) for fid in fids],dtype=float)
                candidates={}
                if j in CHAINS:
                    raw,e,v,w,anchors=personalized(t[:,:,3:6],t[:,:,6],CHAINS[j])
                    for mode in ('blend','residual'):
                        candidates[mode],used=hybrid(orig,raw,e,v,w,mode)
                    anchor_report[rec][j]={'anchors':anchors,'eligible':int(used.sum()),'count':len(frames)}
                else:candidates={'blend':orig,'residual':orig}
                for policy in POLICIES:
                    cand=candidates[policy.split('_')[0]]
                    for fid,r,x,y in zip(fids,target,orig,cand):
                        b,c=angle(float(x)),angle(float(y));bc,cc=category(j,b),category(j,c)
                        if policy.endswith('_or') and bc is not None and cc is not None:cc=max(bc,cc)
                        rows[policy].append({'id':fid,'joint':j,'reference_stream':STREAM,'reference_deg':r,'baseline_deg':b,'candidate_deg':c,'baseline_category':bc,'candidate_category':cc})
    assert len(ids)==10072 and set(p['blend'])==set(p['expanded'])==ids
    report={'scope':'Fixed same-camera hybrid of frozen per-joint winner and personalized direct MediaPipe Full geometry, historical subject breakdown, no independent holdout. Risk OR changes only category, knees unchanged. All-frame denominators, full RULA/REBA scores unavailable. Not production approved.','prediction_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'frame_views':len(ids),'anchor_and_eligibility':anchor_report,'policies':{}}
    for pol,rr in rows.items():
        out={}
        for j in JOINTS:
            r=[x for x in rr if x['joint']==j];assert {x['id'] for x in r}==ids and len(r)==len(ids)
            groups={'all':summary(j,r)}
            for name,i in [('by_subject',0),('by_task',1),('by_camera',2)]:
                groups[name]={k:summary(j,[x for x in r if x['id'].split('-')[i]==k]) for k in sorted({x['id'].split('-')[i] for x in r})}
            out[j]=groups
        report['policies'][pol]=out
    policies=report.pop('policies')
    report['policy_files']={}
    for pol, body in policies.items():
        dest=a.out.with_name(a.out.stem+'-'+pol+a.out.suffix);dest.write_text(json.dumps(body,separators=(',',':'),allow_nan=False)+'\n');report['policy_files'][pol]=dest.name
    a.out.write_text(json.dumps(report,separators=(',',':'),allow_nan=False)+'\n')
    for pol,out in policies.items():
        for j in CHAINS:
            m=out[j]['all'];b,c=m['baseline'],m['candidate']
            print(pol,j,[(k,round(b[k],2),round(c[k],2)) for k in ('mae_deg','p90_deg','exact_pct_all','elevated_recall_pct_all','elevated_precision_pct','false_elevated_pct_all_low')],m['failures'])
    for j in CHAINS:
        vals=[x[j] for x in anchor_report.values()];print(j,'eligible',sum(x['eligible'] for x in vals),'/',len(ids))
if __name__=='__main__':main()

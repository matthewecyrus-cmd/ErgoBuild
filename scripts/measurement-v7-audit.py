"""Replay the user-supplied v7 bundle against frozen same-camera observations.
Export a locked retrospective component CSV separately; no grand-score claims.
"""
import argparse,csv,hashlib,json,math,sys
from pathlib import Path
import numpy as np
from measurement_hybrid import personalized,hybrid
from measurement_release_gate import category,angle,evaluate,JOINTS
FIELDS=['subject_id','recording_id','camera_id','frame_id','score_type','ref_score','baseline_score','hybrid_score','ref_angle_deg','baseline_angle_deg','hybrid_angle_deg','cohort_status']
CHAINS={'leftElbow':(0,2,4),'rightElbow':(1,3,5)}
def main():
    ap=argparse.ArgumentParser()
    for k in ('artifacts','bundle','csv','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();sys.path.insert(0,str(a.bundle.resolve()))
    from engine.sequence_bone_lengths import estimate_sequence_bone_lengths,reconstruct_shoulder_to_wrist_elbow_deg,compute_raw_elbow_flexion_deg
    from router.hybrid_gated_router import route_elbow_frame
    from router.subject_adaptive_router import SubjectAdaptiveRouter
    root=a.artifacts/'dof';manifest=json.loads((root/'manifest.json').read_text())
    predpath=a.artifacts/'17234629522'/'locked-predictions.json';p=json.loads(predpath.read_text())
    rows={k:{j:[] for j in JOINTS} for k in ('residual','v7_fixed','v7_adaptive')}
    max_delta=0.;common_count=0;ids=set();export=[];reasons={}
    for key,m in sorted(manifest.items()):
        subject,task=key.split('-');raw=(root/(key+'.csv')).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==m['sha256'] and m['row_count_matches']
        ref=list(csv.DictReader(raw.decode('utf-8-sig').splitlines()));assert len(ref)==m['native_video_count']
        for cam in (0,2):
            rec=f'{key}-{cam}';z=np.load(a.artifacts/'17259429570'/(rec+'.npz'));frames=z['frames'];assert int(z['count'])==len(ref) and np.array_equal(frames,np.arange(0,len(ref),4))
            fids=[f'{rec}-{f}' for f in frames];ids.update(fids);t=z['tracks'][:,0]
            for j in JOINTS:
                side='Left' if j.startswith('left') else 'Right';limb='Elbow' if j in CHAINS else 'Knee'
                ref_deg=[abs(math.degrees(float(ref[f][f'{side}_{limb}_Flexion_Extension[rad]']))) for f in frames]
                b=np.array([angle(p['blend' if j in CHAINS else 'expanded'][fid].get(j)) for fid in fids],dtype=float)
                modes={'residual':b,'v7_fixed':b,'v7_adaptive':b}
                if j in CHAINS:
                    chain=CHAINS[j];r,e,v,weight,_=personalized(t[:,:,3:6],t[:,:,6],chain)
                    modes['residual'],_=hybrid(b,r,e,v,weight,'residual')
                    s,el,w=(t[:,i,3:6] for i in chain);cs,ce,cw=(t[:,i,6] for i in chain);q=np.minimum(np.minimum(cs,ce),cw)
                    lengths=estimate_sequence_bone_lengths(s,el,w,cs,ce,cw)
                    ik=reconstruct_shoulder_to_wrist_elbow_deg(s,el,w,lengths);rawdeg=compute_raw_elbow_flexion_deg(s,el,w)
                    ok=np.isfinite(ik)&np.isfinite(rawdeg);common_count+=int(ok.sum())
                    if ok.any():max_delta=max(max_delta,float(abs(ik[ok]-rawdeg[ok]).max()))
                    # Reset adaptive state for each recording and joint; do not mix cameras or sides.
                    ad=SubjectAdaptiveRouter();fixed=[];adaptive=[]
                    for bb,kk,cc in zip(b,ik,q):
                        a1,reason1=route_elbow_frame(float(bb),float(kk),float(cc),task)
                        a2,reason2=ad.route(subject,float(bb),float(kk),float(cc),task)
                        fixed.append(a1);adaptive.append(a2)
                        for name,reason in [('fixed',reason1),('adaptive',reason2)]:
                            k=name+':'+reason;reasons[k]=reasons.get(k,0)+1
                    modes['v7_fixed']=fixed;modes['v7_adaptive']=adaptive
                for mode,ys in modes.items():
                    for fid,f,r,x,y in zip(fids,frames,ref_deg,b,ys):
                        bb=angle(float(x));yy=angle(float(y)) if y is not None else None
                        rc,bc,yc=category(j,r),category(j,bb),category(j,yy)
                        rows[mode][j].append({'id':fid,'reference_deg':r,'baseline_deg':bb,'candidate_deg':yy,'baseline_category':bc,'candidate_category':yc})
                        if mode=='residual':
                            export.append(dict(zip(FIELDS,[subject,key,cam,int(f),j+'_base_component',rc,bc,yc,r,bb,yy,'retrospective_exposed_not_independent'])))
    assert len(ids)==10072 and set(p['blend'])==set(p['expanded'])==ids and len(export)==4*len(ids)
    with a.csv.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(export)
    out={'scope':'Retrospective historical component scores, not expert grand scores or independent holdout. V7 supplied code evaluated as-is except adaptive state reset per recording and elbow. No production promotion.',
         'frame_views':len(ids),'csv_rows':len(export),'csv_sha256':hashlib.sha256(a.csv.read_bytes()).hexdigest(),'frozen_prediction_sha256':hashlib.sha256(predpath.read_bytes()).hexdigest(),
         'v7_raw_vs_nominal_reconstruction':{'common_estimates':common_count,'max_abs_delta_deg':max_delta},'reason_counts':reasons,'policies':{}}
    for mode,m in rows.items():
        out['policies'][mode]={}
        for j,rr in m.items():
            assert len(rr)==len(ids) and {r['id'] for r in rr}==ids
            stats={'all':evaluate(j,rr),'by_subject':{s:evaluate(j,[r for r in rr if r['id'].split('-')[0]==s]) for s in sorted({r['id'].split('-')[0] for r in rr})}}
            out['policies'][mode][j]=stats
            if j in CHAINS:
                b,c=stats['all']['baseline'],stats['all']['candidate'];print(mode,j,'MAE',round(b['mae_deg'],3),round(c['mae_deg'],3),'exact',round(b['exact_pct_all'],2),round(c['exact_pct_all'],2),'recall',round(b['elevated_recall_pct_all'],2),round(c['elevated_recall_pct_all'],2),'false',round(b['false_elevated_pct_all_low'],2),round(c['false_elevated_pct_all_low'],2))
    a.out.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    print('reconstruction delta',max_delta,'n',common_count,'CSV',len(export),out['csv_sha256'])
if __name__=='__main__':main()

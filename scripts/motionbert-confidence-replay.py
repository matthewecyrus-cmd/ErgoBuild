"""Replay the confidence sweep on archived MotionBERT predictions, no inference."""
import json,math,os
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('ERGO_MOTIONBERT_EVIDENCE_DIR', '.')).resolve()
def read(name):return json.loads((ROOT/'benchmark-work'/name).read_text())
def nearest(x,q=.90):return float(np.sort(x)[math.ceil(q*len(x))-1]) if len(x) else None
def band(x):return np.where((x>=60)&(x<=100),1,2)
def run():
    data=read('motionbert-full-results.json');base=read('baseline-full-results.json')
    by_id={r['id']:r for r in base['rows']}
    rows=data['rows'];assert len(rows)==len(by_id)==1322 and len({r['id'] for r in rows})==1322
    conf={}
    for cam in (0,2):
        p=ROOT/'arms133'/f'4827-SideOverhead-{cam}.npz'
        with np.load(p,allow_pickle=False) as z:
            f=z['frames'];v=z['tracks'];assert np.array_equal(f,np.arange(0,2644,4)) and v.shape==(661,133,3)
            for i,frame in enumerate(f):
                conf[f'4827-SideOverhead-{cam}-{frame}']=float(np.min(v[i,[6,8,10],2]))
    assert set(conf)==set(by_id)
    for r in rows:
        assert r['expected']==by_id[r['id']]['expected'] and r['frame']==int(r['id'].split('-')[-1])
    def stats(rr,threshold):
        y=np.array([r['expected']['rightElbow'] for r in rr]);p=np.array([r['actual']['rightElbow'] for r in rr]);p2=np.array([by_id[r['id']]['actual']['rightElbow'] for r in rr]);c=np.array([conf[r['id']] for r in rr]);ref_good=np.isfinite(y);assert ref_good.all()
        valid=np.isfinite(p)&np.isfinite(c)&(c>=threshold) if threshold is not None else np.isfinite(p)
        n=int(valid.sum());eligible=len(y);high=(band(y)==2);low=~high;hp=band(p)==2
        def ratio(a,b):return float(a/b) if b else None
        return dict(threshold=threshold,reference_frames=eligible,valid_frames=n,coverage_pct=100*n/eligible,mae_deg=float(np.mean(np.abs(p[valid]-y[valid]))) if n else None,p90_deg_nearest_rank=nearest(np.abs(p[valid]-y[valid])),rula_agree_pct=100*float(np.mean(band(p[valid])==band(y[valid]))) if n else None,reference_elevated=int(high.sum()),detected_elevated=int(np.sum(valid&high&hp)),elevated_detection_all_reference_pct=ratio(100*np.sum(valid&high&hp),high.sum()),elevated_missing=int(np.sum(~valid&high)),elevated_misclassified=int(np.sum(valid&high&~hp)),false_elevated_scored=int(np.sum(valid&low&hp)),baseline_mae_same_frames=float(np.mean(np.abs(p2[valid]-y[valid]))) if n else None)
    out=dict(source_run=51657561835,source_artifact=17796034355,scope='Archived RTMPose-L 133-keypoint to MotionBERT-Lite PyTorch CPU, 4827 SideOverhead only, 10Hz sampled from 40Hz, each camera independent. No new ONNX inference.',confidence='Raw SimCC min(max x,max y) per keypoint, then min of right shoulder, elbow, wrist. Not the new wrapper softmax scores.',cpu_latency_ms_per_frame=None,latency_note='No measured ONNX timing in artifact.',models=read('comparison.json')['models'],thresholds_by_camera={},decision='No deployment threshold locked; previously examined diagnostic.')
    for cam in [0,2,'pooled']:
        rr=[r for r in rows if cam=='pooled' or r['camera']==cam]
        tab=[stats(rr,t) for t in (None,.30,.45,.55,.65,.75,.85)]
        out['thresholds_by_camera'][str(cam)]=tab
        print('CAM',cam)
        for a in tab:
            print(a['threshold'], 'coverage',round(a['coverage_pct'],1),'MAE',round(a['mae_deg'],2) if a['mae_deg'] is not None else None,'P90',round(a['p90_deg_nearest_rank'],2) if a['p90_deg_nearest_rank'] is not None else None,'band',round(a['rula_agree_pct'],1) if a['rula_agree_pct'] is not None else None,'elevated_rec',round(a['elevated_detection_all_reference_pct'],1),'valid',a['valid_frames'],'elevated_miss',a['elevated_missing'],a['elevated_misclassified'])
    (ROOT/'ergopro_validation_report.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':run()

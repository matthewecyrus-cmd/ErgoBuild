"""Frozen solver audit and a conditional RULA band invariant diagnostic.
Predictions use only cached tracks. No changed weights, fitted reference offsets,
cross-camera inference, new models, or videos. Reference access occurs after
prediction; the two simultaneous cameras are evaluated independently.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path

import numpy as np
from ergopro_pose3d import solve_arm_3d
from temporal_solver_v2 import solve_temporal_arm_v2

SUBJECTS=('1012','1118')
TASKS=('Crouching','Lifting','SideOverhead')
CAMERAS=(0,2)

def band(x):
    return np.where((x>=60)&(x<=100),1,2)

def angle(u,v):
    d=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
    return np.degrees(np.arccos(np.clip(np.sum(u*v,axis=-1)/np.maximum(d,1e-9),-1,1)))

def predict(cached,out):
    out.mkdir(parents=True,exist_ok=True)
    for subj in SUBJECTS:
        for task in TASKS:
            for cam in CAMERAS:
                stem=f'{subj}-{task}-{cam}'
                a=np.load(cached/f'{stem}.npz',allow_pickle=False)
                t=a['tracks'][:,0,[1,3,5],:].astype(float)
                frames=a['frames']
                if not np.isfinite(t).all():raise ValueError(f'Nonfinite observations {stem}')
                xy=t[...,:2]
                s,e,w=xy.transpose(1,0,2)
                sv,ev,wv=t[...,6].T
                vt=solve_arm_3d(s,e,w,sv,ev,wv)
                v2,_,v2sum=solve_temporal_arm_v2(s,e,w,sv,ev,wv)
                world=angle(t[:,1,3:6]-t[:,0,3:6],t[:,2,3:6]-t[:,1,3:6])
                image=angle(t[:,1,:3]-t[:,0,:3],t[:,2,:3]-t[:,1,:3])
                u=e-s;v=w-e
                lu=vt['summary']['L_upper_px'];lf=vt['summary']['L_forearm_px']
                du=np.linalg.norm(u,axis=1);dv=np.linalg.norm(v,axis=1)
                # Angles from same-sign and opposite-sign depths are the only
                # distinct included angles for given planar vectors and fixed lengths.
                # Estimated lengths and weak-perspective scale may be wrong;
                # this range is conditional, not a guarantee of actual angle.
                au=np.sqrt(np.maximum(0,lu**2-du**2));av=np.sqrt(np.maximum(0,lf**2-dv**2))
                uu=np.column_stack((u,au))
                same=angle(uu,np.column_stack((v,av)))
                opposite=angle(uu,np.column_stack((v,-av)))
                lower=np.minimum(same,opposite)
                upper=np.maximum(same,opposite)
                # Conservative continuous interval: same RULA score throughout
                # the interval, not just at its endpoints (both could be score 2).
                invariant=((lower>=60)&(upper<=100))|(upper<60)|(lower>100)
                invariant &= np.min(t[...,6],axis=1)>=.65
                score=np.where(invariant,band(lower),0)
                np.savez_compressed(out/f'{stem}.npz',frames=frames,source_count=a['count'],
                    v2=v2,viterbi=np.asarray(vt['elbow_deg']),world=world,image=image,
                    planar=np.asarray(vt['proj_2d_deg']),lower=lower,upper=upper,
                    invariant=invariant,conditional_band=score)
                print('PREDICTED',stem,len(frames),'conditional band coverage',round(100*invariant.mean(),1),flush=True)

def metrics(pred,ref):
    finite=np.isfinite(pred)
    p=pred[finite];r=ref[finite];n=len(p)
    err=np.sort(abs(p-r))
    return {'n':len(ref),'measured':n,'coverage':round(n/len(ref),4),
        'mae':round(float(err.mean()),3) if n else None,
        'p90':round(float(err[math.ceil(.9*n)-1]),3) if n else None,
        'bias':round(float((p-r).mean()),3) if n else None,
        'bandAgreement':round(float((band(p)==band(r)).mean()),4) if n else None,
        'strictPass':bool(n/len(ref)>=.95 and n and err.mean()<=5 and err[math.ceil(.9*n)-1]<=10 and (band(p)==band(r)).mean()>=.85)}

def reference_angle(row):
    def p(j):return np.array([float(row[f'Right_{j}_{ax}[mm]']) for ax in 'XYZ'])
    s,e,w=[p(j) for j in ('Shoulder','Elbow','Wrist')]
    return float(angle(e-s,w-e))

def get_calibrations(subjects):
    import cv2
    import tempfile
    import re
    from comfi_recovery_archive import get_archive, CHECKSUMS
    CHECKSUMS['cam_params.zip']='ad4af29016b28e3cb7a52687cf4ce12e'
    cal={}
    with get_archive('cam_params.zip') as z:
        names=z.namelist()
        for subj in subjects:
            prefix=f'cam_params/{subj}'
            pattern=re.compile(r'^'+prefix+r'/extrinsics/cam_to_world/camera_(\d+)/soder[.]txt$')
            cameras=sorted({int(m.group(1)) for name in names if (m:=pattern.match(name))})
            print('AVAILABLE_CAMERAS',subj,cameras,flush=True)
            if not {0,2}.issubset(cameras):raise ValueError(f'Expected cameras 0 and 2 for {subj}')
            for cam in cameras:
                raw=z.read(f'{prefix}/extrinsics/cam_to_world/camera_{cam}/soder.txt').decode()
                ls=raw.splitlines()
                ri=ls.index('Rotation Matrix (R):')+1
                di=ls.index('Translation Vector (d):')+1
                R=np.loadtxt(ls[ri:ri+3]);d=np.loadtxt([ls[di]]).reshape(3)
                if abs(np.linalg.det(R)-1)>.01:raise ValueError('Improper rotation')
                with tempfile.NamedTemporaryFile(suffix='.yaml') as f:
                    f.write(z.read(f'{prefix}/intrinsics/camera_{cam}_intrinsics.yaml'));f.flush()
                    fs=cv2.FileStorage(f.name, cv2.FILE_STORAGE_READ)
                    # Dataset official calibration keys.
                    K=fs.getNode('K').mat()
                    D=fs.getNode('D').mat()
                    fs.release()
                if K is None or D is None:raise ValueError(f'Invalid camera calibration {subj}/{cam}')
                cal[subj,cam]=(K,D,R,d)
    return cal

def project_xyz(xyz,cal):
    import cv2
    K,D,R,d=cal
    points=(xyz-d)@R
    if (points[...,2]<=0).any():raise ValueError('Behind camera')
    px=cv2.projectPoints(points.reshape(-1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(xyz.shape[:-1]+(2,))
    return angle(px[:,1]-px[:,0],px[:,2]-px[:,1])

def report(predictions,out):
    from comfi_recovery_archive import get_archive
    results=[]
    rows=[]
    projected=[]
    cal=get_calibrations(SUBJECTS)
    with get_archive('mocap.zip') as z:
        for subj in SUBJECTS:
            for task in TASKS:
                member=f'mocap/aligned/{subj}/{task}/joint_center_positions.csv'
                native=list(csv.DictReader(io.StringIO(z.read(member).decode('utf-8-sig'))))
                refs=np.array([reference_angle(r) for r in native])
                xyz=np.array([[[float(r[f'Right_{j}_{ax}[mm]'])/1000 for ax in 'XYZ'] for j in ('Shoulder','Elbow','Wrist')] for r in native])[::4]
                for cam in sorted(c for s,c in cal if s==subj):
                    pro=project_xyz(xyz,cal[subj,cam])
                    projection_result={'recording':f'{subj}-{task}-{cam}','reference3dMean':round(float(refs[::4].mean()),3),
                        'projected2dMean':round(float(pro.mean()),3),'idealProjection':metrics(pro,refs[::4])}
                    projected.append(projection_result)
                    print('IDEAL_PROJECTION',json.dumps(projection_result),flush=True)
                if not np.isfinite(refs).all():raise ValueError(f'Bad reference {member}')
                for cam in CAMERAS:
                    stem=f'{subj}-{task}-{cam}'
                    a=np.load(predictions/f'{stem}.npz',allow_pickle=False)
                    f=a['frames']
                    if len(refs)!=int(a['source_count']) or not np.array_equal(f,np.arange(0,len(refs),4)):
                        raise ValueError(f'Native frame alignment mismatch {stem}: {len(refs)} vs {a["source_count"]}')
                    y=refs[f]
                    q=a['invariant']
                    diagnostic={'coverage':round(float(q.mean()),4),'measured':int(q.sum()),
                        'agreement':round(float((a['conditional_band'][q]==band(y[q])).mean()),4) if q.any() else None,
                        'referenceInsideConditionalAngleRange':round(float(((y>=a['lower'])&(y<=a['upper'])).mean()),4)}
                    models={m:metrics(a[m],y) for m in ('planar','world','image','v2','viterbi')}
                    for idx,frame in enumerate(f):
                        rows.append({'id':f'{stem}-{frame}','subject':subj,'task':task,'camera':cam,'frame':int(frame),
                            'expected':{'rightElbow':float(y[idx])},
                            'actual':{'rightElbow':float(a['viterbi'][idx])},
                            'actualRaw':{'rightElbow':float(a['viterbi'][idx])},'fit':{},'accepted':True,'review':[]})
                    result={'recording':stem,'reference_frames':int(len(refs)),'evaluated_frames':len(f),
                            'models':models,'conditionalBand':diagnostic}
                    results.append(result)
                    print('AUDIT',json.dumps(result),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'audit.json').write_text(json.dumps({'scope':'Exploratory, 2 subjects, 3 tasks, 2 separate cameras at 10 Hz; prior solver development subjects, not product certification. Conditional branch agreement is not a validated uncertainty estimate. No change to production.', 'records':results,'idealProjectionAllFourCameras':projected},indent=2,allow_nan=False))
    (out/'results.json').write_text(json.dumps({'dataset':'COMFI v5 CC BY 4.0','subjects':list(SUBJECTS),'trials':[], 'rows':rows},indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['predict','report'])
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    (predict if a.mode=='predict' else report)(a.input,a.output)

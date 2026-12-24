"""Research-only, isolated model comparison. No calibration, fitting or fusion.
MeTRAbs uses its own person detector and H36M 3D joints. All methods use the
same 40 Hz source IDs sampled at 10 Hz. Never modify frozen MB evidence.
"""
import argparse, hashlib, json, os, re, sys, time, tempfile
from pathlib import Path
import numpy as np
import motionbert_comfi as mb

SUBJECT='4827'
TASKS=('Crouching','SideOverhead')
CAMS=(0,2)
SKELETON='h36m_17'
MODEL_URL='https://omnomnom.vision.rwth-aachen.de/data/metrabs/metrabs_eff2l_y4_384px_800k_28ds.tar.gz'
KEY='rightElbow'
NUM_AUG=5
FOV=55.0
RTM_SHA='8cfecfc2226d8e14b510c2fd28442226c518b4d60690535753187877411d4005'

def elbow_ids(names):
    names=[re.sub('[^a-z0-9]','',n.lower()) for n in names]
    aliases=[{'rsho','rshoulder','rightshoulder','shoulderr','shoulderright'},
             {'relb','relbow','rightelbow','elbowr','elbowright'},
             {'rwri','rwrist','rightwrist','wristr','wristright'}]
    ids=[]
    for group in aliases:
        matches=[i for i,n in enumerate(names) if n in group]
        if len(matches)!=1: raise ValueError(f'Cannot uniquely map {group}: {names}')
        ids.append(matches[0])
    return tuple(ids)

def angle(pose,ids):
    return mb.flexion(*(pose[:,j,:] for j in ids))

def load_metrabs(model_dir):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.set_visible_devices([], 'GPU')
    model=tf.saved_model.load(str(model_dir))
    names=[x.decode() for x in model.per_skeleton_joint_names[SKELETON].numpy()]
    ids=elbow_ids(names)
    print('METRABS_NAMES',names,'RIGHT_ELBOW',ids,'DEVICES',tf.config.list_logical_devices(),flush=True)
    def predict(rgb):
        p=model.detect_poses(tf.convert_to_tensor(rgb,dtype=tf.uint8), skeleton=SKELETON,
            default_fov_degrees=FOV, num_aug=NUM_AUG, average_aug=True, internal_batch_size=NUM_AUG,
            max_detections=1, suppress_implausible_poses=True)
        poses=p['poses3d'].numpy(); boxes=p['boxes'].numpy(); p2=p['poses2d'].numpy()
        if poses.shape!=(len(boxes),len(names),3) or p2.shape!=(len(boxes),len(names),2) or len(boxes)>1:
            raise RuntimeError(f'Unexpected pose result {poses.shape} {boxes.shape} {p2.shape}')
        if not len(boxes):
            return np.full((len(names),3),np.nan,np.float32),np.full((len(names),2),np.nan,np.float32),np.full(5,np.nan,np.float32)
        return poses[0],p2[0],boxes[0]
    return predict,names,ids

def preflight(predict,image_path,ids):
    import cv2
    img=cv2.imread(str(image_path))
    if img is None: raise ValueError('Official sample image unavailable')
    rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    elapsed=[]
    for i in range(3):
        start=time.monotonic();p,xy,box=predict(rgb);elapsed.append(time.monotonic()-start)
        a=angle(p[None],ids)[0]
        if not np.isfinite(a): raise RuntimeError('MeTRAbs CPU smoke test: no finite pose on official sample')
        print('CPU_SMOKE',i, 'seconds',round(elapsed[-1],3),'angle',round(float(a),3),flush=True)
    return dict(cpu=True,warmSeconds=float(np.median(elapsed[1:])),resolution=list(rgb.shape),numAug=NUM_AUG)

def rtm_sampler(model_zip):
    # Frozen arm-pixels.py sampling logic, expanded to all 133 points for the
    # Crouching control only. No altered network or crop/normalization.
    import zipfile, cv2, onnxruntime as ort
    with zipfile.ZipFile(model_zip) as z:
        raw=z.read(next(k for k in z.namelist() if k.endswith('.onnx')))
    if hashlib.sha256(raw).hexdigest()!=RTM_SHA: raise RuntimeError('RTMPose hash mismatch')
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    net=ort.InferenceSession(raw,opts,providers=['CPUExecutionProvider'])
    input_name=net.get_inputs()[0].name
    def sample(frame,pts):
        good=pts[(pts[:,:,6]>.25)&np.isfinite(pts[:,:,0]),:2]
        if len(good)<6:return np.full((133,3),np.nan)
        lo,hi=good.min(0),good.max(0)
        span=max((hi[1]-lo[1])*1.47,(hi[0]-lo[0])*1.7,40.)
        center=(lo+hi)/2;center[1]-=.065*span
        scale=384/span
        mat=np.array([[scale,0,144-center[0]*scale],[0,scale,192-center[1]*scale]])
        img=cv2.warpAffine(frame,mat,(288,384)).astype('f')
        img=(img-[103.53,116.28,123.675])/[57.375,57.12,58.395]
        x,y=sorted(net.run(None,{input_name:img.transpose(2,0,1)[None].astype('f')}),key=lambda v:v.shape[-1])
        assert x.shape[1:]==(133,576) and y.shape[1:]==(133,768)
        p=np.stack([x[0].argmax(1)/2,y[0].argmax(1)/2],1)
        p=(p-[144,192])/scale+center
        confidence=np.minimum(x[0].max(1),y[0].max(1))
        return np.column_stack([p,confidence])
    return sample

def source_frames(path,count,frames):
    import cv2
    cap=cv2.VideoCapture(str(path))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=count or abs(cap.get(cv2.CAP_PROP_FPS)-40)>.1:
            raise RuntimeError('Unexpected source frame count or fps')
        j=0
        for i in range(count):
            ok,img=cap.read()
            if not ok: raise RuntimeError(f'Decoding failed at {i}')
            if j<len(frames) and i==frames[j]:
                yield j,img
                j+=1
        if j!=len(frames): raise RuntimeError('Lost requested frames')
    finally: cap.release()

def run_trial(args):
    import cv2
    from comfi_recovery_archive import get_archive
    cv2.setNumThreads(1)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    stem=f'{SUBJECT}-{args.task}-{args.camera}'
    prior=np.load(Path(args.cached)/'tracks'/(stem+'.npz'),allow_pickle=False)
    old=np.load(Path(args.cached)/'arms'/(stem+'.npz'),allow_pickle=False)
    frames=prior['frames']; count=int(prior['count'])
    expected_count={'Crouching':689,'SideOverhead':2644}[args.task]
    if count!=expected_count or not np.array_equal(frames,np.arange(0,count,4)) or not np.array_equal(frames,old['frames']):
        raise RuntimeError('Cached frame alignment mismatch')
    # Must prove model operates on a CPU before even opening the COMFI archive.
    predict,names,ids=load_metrabs(args.model_dir)
    smoke=preflight(predict,args.sample,ids)
    print('PREFLIGHT_PASSED',json.dumps(smoke), 'plannedFrames',len(frames),flush=True)
    if smoke['warmSeconds']*len(frames)>15500:
        raise RuntimeError('CPU estimate exceeds runner budget; GPU required before COMFI download')
    mb.json_write(out/(stem+'-runtime.json'),dict(smoke=smoke,modelUrl=MODEL_URL,modelArchiveSha256=args.model_sha,tfVersion=__import__('tensorflow').__version__,jointNames=names,rightElbowIndices=ids,defaultFov=FOV))
    with tempfile.TemporaryDirectory() as tmp:
        clip=Path(tmp)/'trial.mp4'
        with get_archive('videos6.zip') as archive:
            key=(SUBJECT,args.task,f'camera_{args.camera}.mp4')
            matches=[m for m in archive.namelist() if tuple(m.split('/')[-3:])==key]
            if len(matches)!=1: raise RuntimeError(f'Expected exactly one COMFI member: {key}')
            print('TARGETED_MEMBER',matches[0],flush=True)
            clip.write_bytes(archive.read(matches[0]))
        if args.task=='Crouching':
            sample=rtm_sampler(args.rtm_zip)
            raw=np.asarray([sample(img,prior['tracks'][i]) for i,img in source_frames(clip,count,frames)],np.float32)
            if raw.shape!=(len(frames),133,3): raise RuntimeError('133 replay shape mismatch')
            retained=raw[:,[*range(5,13),*range(91,133)],:]
            delta=np.abs(retained-old['tracks']);v=np.isfinite(delta)
            parity=dict(meanAbs=float(delta[v].mean()),maxAbs=float(delta[v].max()),equalNanPattern=bool(np.array_equal(np.isnan(retained),np.isnan(old['tracks']))))
            mb.json_write(out/(stem+'-rtm-parity.json'),parity)
            np.savez_compressed(out/(stem+'-rtm133.npz'),frames=frames,tracks=raw)
            del sample,raw
        poses=[]; xy=[]; boxes=[]; start=time.monotonic()
        for j,img in source_frames(clip,count,frames):
            p,q,b=predict(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            poses.append(p);xy.append(q);boxes.append(b)
            if j%20==0 or j+1==len(frames):
                print('METRABS_PROGRESS',stem,j+1,len(frames),'elapsed',round(time.monotonic()-start,1),flush=True)
        p=np.asarray(poses);q=np.asarray(xy);b=np.asarray(boxes)
        assert p.shape==(len(frames),len(names),3)
        np.savez_compressed(out/(stem+'-metrabs.npz'),frames=frames,pose3d=p,pose2d=q,boxes=b,joint_names=np.asarray(names),right_elbow=np.asarray(ids))
    print('TRIAL_DONE',stem,'valid',int(np.isfinite(angle(p,ids)).sum()),flush=True)

def make_rows(task,cam,frames,ref,angles,label,det_conf=None):
    rs=[]
    for i,f in enumerate(frames):
        f=int(f); expected=float(ref['angles'][f//4][KEY]); actual={KEY:float(angles[i])} if np.isfinite(angles[i]) else {}
        if not np.isfinite(expected): raise RuntimeError('Nonfinite reference')
        row=dict(id=f'{SUBJECT}-{task}-{cam}-{f}',subject=SUBJECT,task=task,camera=cam,frame=f,sourceTime=f/40,
            expected={KEY:expected},actual=actual,actualRaw=actual.copy(),fit={},accepted=bool(actual),review=[] if actual else [KEY],model=label)
        if det_conf is not None:row['personDetectionConfidence']=float(det_conf[i]) if np.isfinite(det_conf[i]) else None
        rs.append(row)
    return rs

def result(rows,models,label):
    trials=[dict(subject=SUBJECT,task=t,camera=c,sourceFrames={'Crouching':689,'SideOverhead':2644}[t],sampleStride=4,sourceFPS=40,inferenceFPS=10) for t,c in sorted({(r['task'],r['camera']) for r in rows})]
    return dict(dataset='COMFI v4 (10.5281/zenodo.17223909), stride 4',subjects=[SUBJECT],trials=trials,model=label,rows=rows)

def report(args):
    p=Path(args.predictions); out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    frozen=Path(args.frozen)/'benchmark-work'; cached=Path(args.cached)
    frozen_mb=json.loads((frozen/'motionbert-full-results.json').read_text())
    frozen_base=json.loads((frozen/'baseline-full-results.json').read_text())
    frozen_data={'motionbert':{r['id']:r for r in frozen_mb['rows']},'baseline':{r['id']:r for r in frozen_base['rows']}}
    # Crouching only uses identical, pinned MotionBERT-Lite inference; freeze SideOverhead output.
    infer=mb.load_model(args.motionbert_root,args.checkpoint)
    preds={}
    for t in TASKS:
        for c in CAMS:
            stem=f'{SUBJECT}-{t}-{c}'
            a=np.load(p/(stem+'-metrabs.npz'),allow_pickle=False)
            old=np.load(cached/'arms'/(stem+'.npz'),allow_pickle=False)
            frames=a['frames']
            if not np.array_equal(frames,old['frames']):raise RuntimeError('MeTRAbs frame alignment mismatch')
            if tuple(a['right_elbow'])!=elbow_ids(list(a['joint_names'])):raise RuntimeError('MeTRAbs joint map mismatch')
            ma=angle(a['pose3d'],tuple(a['right_elbow']));ba=angle(old['tracks'][...,:2],(1,3,5))
            if t=='Crouching':
                fresh=np.load(p/(stem+'-rtm133.npz'),allow_pickle=False)
                if not np.array_equal(fresh['frames'],frames):raise RuntimeError('Crouching frame alignment mismatch')
                lift=mb.temporal_inference(mb.normalize_clip(mb.coco_to_h36m(fresh['tracks'])),infer)
                mb_a=angle(lift,(14,15,16));np.savez_compressed(out/(stem+'-motionbert.npz'),frames=frames,pose3d=lift)
            else:
                mb_a=np.array([frozen_data['motionbert'][f'{stem}-{int(f)}']['actual'].get(KEY,np.nan) for f in frames])
                old_b=np.array([frozen_data['baseline'][f'{stem}-{int(f)}']['actual'].get(KEY,np.nan) for f in frames])
                if not np.allclose(ba,old_b,equal_nan=True,atol=1e-6):raise RuntimeError('Frozen baseline mismatch')
                ba=old_b
            preds[t,c]=(frames,ma,ba,mb_a,a['boxes'][:,4])
    # Ground truth is read only once all predictions are materialized.
    allrows={k:[] for k in ('metrabs','baseline','motionbert')}
    for (t,c),(frames,ma,ba,mb_a,conf) in preds.items():
        ref=json.loads((Path(args.reference)/f'{SUBJECT}-{t}.json').read_text())
        if not np.array_equal(frames,np.arange(0,ref['count'],4)) or len(frames)!=len(ref['angles']):raise RuntimeError('Reference misalignment')
        for label,values in [('metrabs',ma),('baseline',ba),('motionbert',mb_a)]:
            rs=make_rows(t,c,frames,ref,values,label,conf if label=='metrabs' else None)
            if t=='SideOverhead' and label in frozen_data:
                for r in rs:
                    old=frozen_data[label][r['id']]
                    if r['expected'][KEY]!=old['expected'][KEY] or r['actual'].get(KEY)!=old['actual'].get(KEY):raise RuntimeError('Frozen reference/prediction mismatch')
            allrows[label].extend(rs)
    script=Path(__file__).with_name('comfi-report.py').resolve(); summary={}
    for label,rows in allrows.items():
        full=result(rows,None,label);mb.json_write(out/(label+'-results.json'),full)
        roll=mb.report_for(full,out/(label+'-report.json'),script)
        if label=='metrabs':mb.json_write(out/'results.json',full);mb.json_write(out/'report.json',roll)
        for t in TASKS:
            for c in CAMS:
                subset=[r for r in rows if r['task']==t and r['camera']==c]
                for scope,rs in [('full',subset)]+([('cluster',[r for r in subset if 2496<=r['frame']<=2544])] if t=='SideOverhead' else []):
                    name=f'{label}-{t}-{c}-{scope}';data=result(rs,None,label)
                    rep=mb.report_for(data,out/(name+'-report.json'),script)
                    summary.setdefault(t,{}).setdefault(str(c),{}).setdefault(scope,{})[label]=rep['overall'][KEY]
    mb.json_write(out/'comparison.json',dict(protocol='Single-camera only; MeTRAbs EffNetV2-L 384, H36M, 5 TTA, own detector, default FOV 55; missing output not interpolated. Frozen MB SideOverhead; identical Lite replay Crouching. Nearest-rank P90. Diagnostic subject only; coverage is numerical, not verified visibility.',comparison=summary))
    print('COMPARISON',json.dumps(summary),flush=True)

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    t=s.add_parser('trial');t.add_argument('--task',choices=TASKS,required=True);t.add_argument('--camera',type=int,choices=CAMS,required=True);t.add_argument('--model-dir',required=True);t.add_argument('--model-sha',required=True);t.add_argument('--sample',required=True);t.add_argument('--rtm-zip',default='model.zip');t.add_argument('--cached',default='cached');t.add_argument('--output',default='trial-work')
    r=s.add_parser('report');r.add_argument('--predictions',default='predictions');r.add_argument('--frozen',default='frozen');r.add_argument('--cached',default='cached');r.add_argument('--reference',default='blindref');r.add_argument('--output',default='benchmark-work');r.add_argument('--motionbert-root',required=True);r.add_argument('--checkpoint',required=True)
    a=p.parse_args();(run_trial if a.cmd=='trial' else report)(a)
if __name__=='__main__':main()

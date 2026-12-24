"""CPU-only direct Heavy Pose Landmarker, native 40 Hz, independently per camera.
No custom correction, fitting, interpolation, mirror ensemble or cross-view fusion.
Inference writes all frames before the report job obtains the reference.
"""
import argparse,csv,io,json,math,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
from benchmark_model_gate import approve

SUBJECT='4827'
TASKS={'Crouching':689,'SideOverhead':2644}
CAMERAS=(0,2)
MODEL_ID='blazepose-ghum-heavy-fp16-v1'
KEY='rightElbow'
J=(12,14,16)

def write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False))

def flexion(shoulder,elbow,wrist):
    a=elbow-shoulder;b=wrist-elbow
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    cos=np.divide(np.sum(a*b,axis=-1),den,out=np.full_like(den,np.nan,dtype=float),where=np.isfinite(den)&(den>1e-8))
    return np.degrees(np.arccos(np.clip(cos,-1,1)))

def angles(world):
    return flexion(*(world[...,i,:] for i in J))

def landmarker(weights):
    from mediapipe.tasks.python import vision, BaseOptions
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(weights),delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,num_poses=1,output_segmentation_masks=False,
        min_pose_detection_confidence=.3,min_pose_presence_confidence=.3,min_tracking_confidence=.3))

def observation(net,bgr,i):
    import cv2,mediapipe as mp
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    result=net.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),i*25)
    world=np.full((33,3),np.nan,np.float32);image=world.copy();confidence=np.full((33,2),np.nan,np.float32)
    if result.pose_landmarks and result.pose_world_landmarks:
        if len(result.pose_landmarks)!=1 or len(result.pose_world_landmarks)!=1 or len(result.pose_landmarks[0])!=33 or len(result.pose_world_landmarks[0])!=33:
            raise RuntimeError('Unexpected pose shape')
        for k,(a,b) in enumerate(zip(result.pose_landmarks[0],result.pose_world_landmarks[0])):
            image[k]=[a.x,a.y,a.z];world[k]=[b.x,b.y,b.z]
            v=[x for x in (a.visibility,b.visibility) if x is not None]
            p=[x for x in (a.presence,b.presence) if x is not None]
            confidence[k]=[min(v) if v else np.nan,min(p) if p else np.nan]
    return world,image,confidence

def smoke(weights,sample):
    import cv2,mediapipe as mp
    img=cv2.imread(str(sample))
    if img is None:raise RuntimeError('Official model smoke-test image not available')
    times=[]
    with landmarker(weights) as net:
        for i in range(3):
            start=time.monotonic();world,_,_=observation(net,img,i);times.append(time.monotonic()-start)
            if not np.isfinite(angles(world)) or not np.isfinite(world).all():raise RuntimeError('CPU smoke test did not produce finite 33-joint pose')
    return dict(cpuSmokePassed=True,delegate='CPU',mediapipeVersion=mp.__version__,sampleSeconds=times,smokeAngle=float(angles(world)))

def trial(args):
    import cv2
    from comfi_recovery_archive import get_archive
    cv2.setNumThreads(1)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    stem=f'{SUBJECT}-{args.task}-{args.camera}'
    # Block unreviewed artifacts and prove actual CPU inference before source video.
    approval=approve(MODEL_ID,args.weights,args.license)
    runtime=smoke(args.weights,args.sample)
    if runtime['mediapipeVersion']!='0.10.21':raise RuntimeError('Unexpected MediaPipe runtime')
    gate={**approval,**runtime}
    write(out/f'{stem}-gate.json',gate)
    print('LICENSE_AND_CPU_GATE_PASSED',json.dumps(gate),flush=True)
    n=TASKS[args.task]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'trial.mp4'
        key=(SUBJECT,args.task,f'camera_{args.camera}.mp4')
        with get_archive('videos6.zip') as archive:
            matches=[m for m in archive.namelist() if tuple(m.split('/')[-3:])==key]
            if len(matches)!=1:raise RuntimeError(f'Expected only one target member {key}')
            print('TARGETED_MEMBER',matches[0],flush=True)
            path.write_bytes(archive.read(matches[0]))
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=n or abs(cap.get(cv2.CAP_PROP_FPS)-40)>.1:
            raise RuntimeError('Unexpected source frame count/fps')
        w=np.full((n,33,3),np.nan,np.float32);im=w.copy();conf=np.full((n,33,2),np.nan,np.float32)
        start=time.monotonic()
        try:
            with landmarker(args.weights) as net:
                for i in range(n):
                    ok,bgr=cap.read()
                    if not ok:raise RuntimeError(f'Decoding failed {stem}/{i}')
                    w[i],im[i],conf[i]=observation(net,bgr,i)
                    if i%100==0 or i+1==n:print('HEAVY_PROGRESS',stem,i+1,n,'elapsed',round(time.monotonic()-start,2),flush=True)
                if cap.read()[0]:raise RuntimeError('Unexpected additional frame')
        finally:cap.release()
        elapsed=time.monotonic()-start
        a=angles(w)
        np.savez_compressed(out/f'{stem}-heavy.npz',frames=np.arange(n),world=w,image=im,confidence=conf,rightElbow=a,sourceFPS=np.array(40),count=np.array(n))
    stats=dict(frames=n,finiteAngles=int(np.isfinite(a).sum()),elapsedSeconds=elapsed,inferenceFramesPerSecond=n/elapsed,scope='decode plus CPU PoseLandmarker, excludes model download and archive extraction')
    write(out/f'{stem}-runtime.json',stats)
    print('HEAVY_DONE',stem,json.dumps(stats),flush=True)

def reference_angle(row):
    def point(name):return np.array([float(row[f'Right_{name}_{ax}[mm]'])/1000 for ax in 'XZY'])
    s,e,w=(point(k) for k in ('Shoulder','Elbow','Wrist'))
    a=e-s;b=w-e;na=np.linalg.norm(a);nb=np.linalg.norm(b)
    if not np.isfinite([na,nb]).all() or min(na,nb)<1e-8:raise RuntimeError('Degenerate reference')
    return math.degrees(math.acos(np.clip(np.dot(a/na,b/nb),-1,1)))

def native_reference(cached_dir):
    from comfi_recovery_archive import get_archive
    refs={}
    with get_archive('mocap.zip') as z:
        for task,n in TASKS.items():
            member=f'mocap/aligned/{SUBJECT}/{task}/joint_center_positions.csv'
            raw=list(csv.DictReader(io.StringIO(z.read(member).decode('utf-8-sig'))))
            if len(raw)!=n:raise RuntimeError('Native mocap frame count mismatch '+task)
            a=np.array([reference_angle(r) for r in raw])
            old=json.loads((Path(cached_dir)/f'{SUBJECT}-{task}.json').read_text())
            b=np.asarray([r[KEY] for r in old['angles']])
            if old['count']!=n or not np.allclose(a[::4],b,rtol=0,atol=1e-8):raise RuntimeError('Native reference does not match frozen sampled reference '+task)
            print('REFERENCE_PARITY',task,len(a),len(b),float(np.max(np.abs(a[::4]-b))),flush=True)
            refs[task]=a
    return refs

def make_rows(task,cam,frames,pred,conf,ref):
    rs=[]
    for i,f in enumerate(frames):
        f=int(f);actual={KEY:float(pred[i])} if np.isfinite(pred[i]) else {}
        v=conf[i,list(J),0];p=conf[i,list(J),1]
        visibility=float(v.min()) if np.isfinite(v).all() else None
        presence=float(p.min()) if np.isfinite(p).all() else None
        flags=[]
        if not actual:flags.append('unmeasurable')
        if visibility is None or visibility<.65:flags.append('low_visibility')
        rs.append(dict(id=f'{SUBJECT}-{task}-{cam}-{f}',subject=SUBJECT,task=task,camera=cam,frame=f,sourceTime=f/40,
            expected={KEY:float(ref[f])},actual=actual,actualRaw=actual.copy(),fit={},accepted=bool(actual),review=[],
            automaticFlags=flags,rightElbowMinVisibility=visibility,rightElbowMinPresence=presence,model=MODEL_ID))
    return rs

def result(rs,stride):
    return dict(dataset='COMFI v5 (10.5281/zenodo.18163808), native 40 Hz aligned optical-marker joint centers; CC-BY-4.0',subjects=[SUBJECT],
        trials=[dict(subject=SUBJECT,task=t,camera=c,sourceFrames=TASKS[t],sourceFPS=40,inferenceFPS=40,evaluationStride=stride) for t,c in sorted({(r['task'],r['camera']) for r in rs})],model=MODEL_ID,rows=rs)

def run_report(rs,out,name,stride):
    data=result(rs,stride)
    write(out/(name+'results.json'),data)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)/'benchmark-work';work.mkdir();write(work/'results.json',data)
        subprocess.run([sys.executable,str(Path(__file__).with_name('comfi-report.py').resolve())],cwd=tmp,check=True)
        rep=json.loads((work/'report.json').read_text())
    write(out/(name+'report.json'),rep)
    return rep

def make_report(args):
    root=Path(args.predictions);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    pred={};gates={};runtimes={}
    # Verify four independent native prediction files before touching mocap.
    for task,n in TASKS.items():
        for cam in CAMERAS:
            stem=f'{SUBJECT}-{task}-{cam}';a=np.load(root/(stem+'-heavy.npz'),allow_pickle=False)
            if not np.array_equal(a['frames'],np.arange(n)) or int(a['sourceFPS'])!=40 or int(a['count'])!=n or a['world'].shape!=(n,33,3):raise RuntimeError('Frame/pose alignment '+stem)
            if not np.allclose(angles(a['world']),a['rightElbow'],equal_nan=True):raise RuntimeError('Stored angles do not match 3D joints')
            g=json.loads((root/(stem+'-gate.json')).read_text())
            if g.get('cpuSmokePassed') is not True or g.get('delegate')!='CPU' or g.get('modelId')!=MODEL_ID:raise RuntimeError('CPU/license gate missing '+stem)
            gates[stem]=g;runtimes[stem]=json.loads((root/(stem+'-runtime.json')).read_text())
            pred[task,cam]=(a['frames'],a['rightElbow'],a['confidence'])
    if len({g['weightsSha256'] for g in gates.values()})!=1:raise RuntimeError('Mixed weights')
    refs=native_reference(args.cached_reference)
    rows=[]
    for (task,cam),(f,a,c) in pred.items():rows.extend(make_rows(task,cam,f,a,c,refs[task]))
    if len(rows)!=6666:raise RuntimeError('Unexpected native sample count')
    full=run_report(rows,out,'',1);matched=[r for r in rows if r['frame']%4==0]
    if len(matched)!=1668:raise RuntimeError('Unexpected matched sample count')
    match=run_report(matched,out,'matched10hz-',4)
    # Matched10Hz refers to scoring cadence only; predictions still use all 40 Hz frames.
    comparison={}
    for task in TASKS:
        comparison[task]={}
        for cam in CAMERAS:
            comparison[task][str(cam)]={}
            for scope,stride,source in [('native',1,rows),('matched',4,matched)]:
                subset=[r for r in source if r['task']==task and r['camera']==cam]
                report=run_report(subset,out,f'{task}-{cam}-{scope}-',stride)
                m=report['overall'][KEY];m['passesRequestedAngleGates']=bool(m['coverage']>=.95 and m['mae'] is not None and m['mae']<=5 and m['p90']<=10)
                m['below65Visibility']=sum('low_visibility' in r['automaticFlags'] for r in subset)/len(subset)
                comparison[task][str(cam)][scope]=m
                if task=='SideOverhead':
                    cluster=[r for r in subset if 2496<=r['frame']<=2544]
                    cl=run_report(cluster,out,f'{task}-{cam}-{scope}-cluster-',stride)
                    comparison[task][str(cam)][scope+'Cluster']=cl['overall'][KEY]
    write(out/'comparison.json',dict(model=MODEL_ID,protocol='Native 40 Hz VIDEO-mode inference, fresh state per independent camera, raw 3D world-joint elbow flexion, no manual review or fit; reference native CSV validated against frozen stride-4 reference; sampled results use same frames as prior benchmarks. Numerical coverage is not verified visibility. Nearest-rank P90 from original comfi-report.py.',nativeOverall=full['overall'][KEY],matchedOverall=match['overall'][KEY],comparison=comparison,gates=gates,runtimes=runtimes))
    print('HEAVY_COMPARISON',json.dumps(comparison),flush=True)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    t=sub.add_parser('trial');t.add_argument('--task',choices=TASKS,required=True);t.add_argument('--camera',type=int,choices=CAMERAS,required=True);t.add_argument('--weights',required=True);t.add_argument('--license',required=True);t.add_argument('--sample',required=True);t.add_argument('--output',default='trial-work')
    r=sub.add_parser('report');r.add_argument('--predictions',default='predictions');r.add_argument('--cached-reference',default='blindref');r.add_argument('--output',default='benchmark-work')
    a=p.parse_args();(trial if a.cmd=='trial' else make_report)(a)
if __name__=='__main__':main()

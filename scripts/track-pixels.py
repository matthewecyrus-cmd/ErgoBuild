"""Extract single-view pixel and world tracks. No reference data is opened."""
from pathlib import Path
import json,os,hashlib,zipfile,contextlib
import cv2,numpy as np
import mediapipe as mp
from comfi_recovery_archive import get_archive
from mediapipe.tasks.python import vision,BaseOptions
cv2.setNumThreads(1)
root=Path('tracks')
root.mkdir(exist_ok=True)
ids=[11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32]
def model():
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='pose.task'),
        running_mode=vision.RunningMode.VIDEO,num_poses=1,
        min_pose_detection_confidence=.3,min_pose_presence_confidence=.3,min_tracking_confidence=.3))
def sample(net,frame,i,flip):
    rgb=cv2.cvtColor(cv2.flip(frame,1) if flip else frame,cv2.COLOR_BGR2RGB)
    out=net.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),25*i)
    result=np.full((len(ids),7),np.nan,np.float32)
    if out.pose_landmarks and out.pose_world_landmarks:
        for j,idx in enumerate(ids):
            k=ids[j^int(flip)]
            a=out.pose_landmarks[0][k];b=out.pose_world_landmarks[0][k]
            result[j]=[(1-a.x if flip else a.x)*rgb.shape[1],a.y*rgb.shape[0],a.z*rgb.shape[1],
                       -b.x if flip else b.x,b.y,b.z,min(a.visibility,b.visibility)]
    return result
def extract(source,member,stem):
    p=Path('trial.mp4')
    p.write_bytes(source.read(member))
    cap=cv2.VideoCapture(str(p))
    n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n>0 and abs(cap.get(cv2.CAP_PROP_FPS)-40)<.1
    tracks=[]
    with model() as direct,model() as mirrored:
        for i in range(n):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f'decode {stem}/{i}')
            if i%4==0:tracks.append([sample(direct,frame,i,False),sample(mirrored,frame,i,True)])
    cap.release();p.unlink()
    np.savez_compressed(root/(stem+'.npz'),tracks=np.array(tracks),frames=np.arange(0,n,4),count=n)
    print('TRACKED',stem,n,len(tracks),flush=True)
subjects=os.environ['SUBJECTS'].split(',')
needed={(s,t,f'camera_{c}.mp4') for s in subjects for t in ('Crouching','Lifting','SideOverhead') for c in (0,2)}
for i in range(1,7):
    with get_archive(f'videos{i}.zip') as archive:
        names={tuple(m.split('/')[-3:]):m for m in archive.namelist() if m.endswith('.mp4')}
        for key in sorted(needed.intersection(names)):
            s,t,name=key
            extract(archive,names[key],s+'-'+t+'-'+name[-5])
            needed.remove(key)
    if not needed:break
assert not needed,needed
(root/'model.sha256').write_text(hashlib.sha256(Path('pose.task').read_bytes()).hexdigest())

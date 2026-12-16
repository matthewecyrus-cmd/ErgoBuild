"""Extract a predetermined COMFI subset. Independent reference angles from
marker-based joint centers, not the evaluated pose-estimation software."""
import csv, io, json, math, os, pathlib, tempfile
import numpy as np
import cv2
from remotezip import RemoteZip
BASE='https://zenodo.org/records/17223909/files/'
ROOT=pathlib.Path('benchmark-work');ROOT.mkdir(exist_ok=True)
TASKS=['Lifting','Crouching','SideOverhead']
CAMERAS=[0,2]
def get(name):return RemoteZip(BASE+name+'?download=1',timeout=120)
def point(row,name):
 # COMFI lab Z up, swap Y/Z into ErgoKit's reflected Y-up convention.
 return np.array([float(row[f'{name}_{axis}[mm]'])/1000 for axis in 'XZY'])
def unit(v):
 n=np.linalg.norm(v)
 if not np.isfinite(n) or n<1e-8:raise ValueError('Degenerate reference')
 return v/n
def angle(a,b):
 return math.degrees(math.acos(np.clip(np.dot(unit(a),unit(b)),-1,1)))
def refs(row):
 g=np.array([0.,1.,0.]);sh={s:point(row,s+'_Shoulder') for s in ['Left','Right']}
 hip={s:point(row,s+'_Hip') for s in ['Left','Right']}
 spine=unit((sh['Left']+sh['Right']-hip['Left']-hip['Right'])/2)
 hr=hip['Right']-hip['Left'];hr=unit(hr-np.dot(hr,g)*g)
 fw=np.cross(hr,g)
 tr=sh['Right']-sh['Left'];tr=unit(tr-np.dot(tr,spine)*spine);tf=np.cross(tr,spine)
 result={'trunkPitch':math.degrees(math.atan2(np.dot(spine,fw),np.dot(spine,g))),
         'trunkSide':math.degrees(math.asin(np.clip(np.dot(spine,hr),-1,1)))}
 for s in ['Left','Right']:
  k=s.lower();el=point(row,s+'_Elbow');wr=point(row,s+'_Wrist');kn=point(row,s+'_Knee');an=point(row,s+'_Ankle')
  u=unit(el-sh[s]);th=kn-hip[s];down=-spine
  result[k+'Elbow']=angle(el-sh[s],wr-el)
  result[k+'Knee']=angle(th,an-kn)
  result[k+'Elevation']=angle(down,u)
  # Sagittal projection is undefined for an exactly lateral arm.
  f,d=np.dot(u,tf),np.dot(u,down)
  if math.hypot(f,d)>=.15:result[k+'Upper']=math.degrees(math.atan2(f,d))
 return result
frames=[];trials=[]
with get('mocap.zip') as mocap,get('videos1.zip') as video:
 vn=set(video.namelist());mn=set(mocap.namelist())
 subjects=sorted({p.split('/')[1] for p in vn if p.endswith('.mp4') and len(p.split('/'))==4})
 eligible=[s for s in subjects if all(f'mocap/aligned/{s}/{t}/joint_center_positions.csv' in mn and all(f'videos1/{s}/{t}/camera_{c}.mp4' in vn for c in CAMERAS) for t in TASKS)]
 split=os.environ.get('COMFI_SPLIT','holdout')
 if split not in ('development','holdout'):raise RuntimeError('Unknown split')
 selected=eligible[:2] if split=='development' else eligible[2:4]
 if split=='holdout' and set(selected)&{'1012','1118'}:raise RuntimeError('Development subject leaked into holdout')
 print('SPLIT',split,'subjects',selected,flush=True)
 if len(selected)!=2:raise RuntimeError(f'Insufficient eligible subjects: {eligible}')
 for subject in selected:
  for task in TASKS:
   source=f'mocap/aligned/{subject}/{task}/joint_center_positions.csv'
   rows=list(csv.DictReader(io.StringIO(mocap.read(source).decode('utf-8-sig'))))
   for cam in CAMERAS:
    stem=f'{subject}-{task}-{cam}';member=f'videos1/{subject}/{task}/camera_{cam}.mp4'
    filename=ROOT/(stem+'.mp4');filename.write_bytes(video.read(member))
    cap=cv2.VideoCapture(str(filename));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    print('TRIAL',stem,'video frames',n,'mocap rows',len(rows),'fps',fps,flush=True)
    # Do not silently match streams with differing counts; require source-aligned 40 Hz frames.
    if n!=len(rows) or abs(fps-40)>.1:raise RuntimeError(f'Unverified synchronization {stem}: {n}/{len(rows)} @ {fps}')
    indices=np.linspace(round(n*.05),round((n-1)*.95),12).round().astype(int)
    for i in indices:
     i=int(i);cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,img=cap.read()
     if not ok:raise RuntimeError(f'Decode failure {stem}/{i}')
     expected=refs(rows[i])
     if not all(math.isfinite(v) for v in expected.values()):raise RuntimeError('Invalid reference')
     image=f'{stem}-{i}.jpg'
     if not cv2.imwrite(str(ROOT/image),img):raise RuntimeError('Image write failure')
     frames.append(dict(id=f'{stem}-{i}',subject=subject,task=task,camera=cam,frame=i,sourceTime=i/40,image=image,expected=expected))
    cap.release();filename.unlink()
    trials.append(dict(subject=subject,task=task,camera=cam,sourceFrames=n))
(ROOT/'manifest.json').write_text(json.dumps(dict(dataset='COMFI v4 DOI 10.5281/zenodo.17223909',split=split,subjects=selected,trials=trials,frames=frames),indent=2))
print('PREPARED',len(frames),'frames',flush=True)

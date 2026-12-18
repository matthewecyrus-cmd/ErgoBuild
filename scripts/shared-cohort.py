"""Extract a predetermined COMFI subset. Independent reference angles from
marker-based joint centers, not the evaluated pose-estimation software."""
import csv, io, json, math, os, pathlib, tempfile
from contextlib import ExitStack
import numpy as np
import cv2
from comfi_recovery_archive import get_archive
BASE='https://zenodo.org/records/17223909/files/'
ROOT=pathlib.Path('benchmark-work');ROOT.mkdir(exist_ok=True)
TASKS=['Lifting','Crouching','SideOverhead']
CAMERAS=[0,2]
def get(name):return get_archive(name)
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
frames=[];trials=[];reference={}
with ExitStack() as stack:
 mocap=stack.enter_context(get('mocap.zip'));mn=set(mocap.namelist())
 # The legacy split value is the inference schema identifier; independent
 # membership is defined below and verified by the frozen scorer.
 split='temporal-development'
 excluded={'1012','1118','1508','1602','1847','2112','2198','2307','3361','4162','4216','4279'}
 rank=0
 if rank not in range(4):raise ValueError('Unexpected preregistered rank')
 target_count=4
 # COMFI splits participants across six archives. Enumerate archive members
 # rather than assume a shared internal folder prefix.
 locations={}
 selected=[]
 for index in range(1,7):
  video=stack.enter_context(get(f'videos{index}.zip'))
  members={}
  for member in video.namelist():
   parts=member.strip('/').split('/')
   if len(parts)<4 or not parts[-1].endswith('.mp4'):continue
   subject,task,name=parts[-3:]
   members[(subject,task,name)]=member
  subjects=sorted({k[0] for k in members})
  for subject in subjects:
   if subject in locations or subject in excluded:continue
   if all(f'mocap/aligned/{subject}/{t}/joint_center_positions.csv' in mn and all((subject,t,f'camera_{c}.mp4') in members for c in CAMERAS) for t in TASKS):
    locations[subject]=(video,members,index);selected.append(subject)
    if len(selected)==target_count:break
  if len(selected)==target_count:break
 print('SPLIT',split,'subjects',selected,'archives',[locations[s][2] for s in selected],flush=True)
 if len(selected)!=target_count:raise RuntimeError('Insufficient eligible subjects in all six archives')
 cohort=selected.copy()
 for rank in [int(v) for v in os.environ['RANKS'].split(',')]:
  assert rank in range(4)
  ROOT=pathlib.Path('staging')/str(rank)
  ROOT.mkdir(parents=True,exist_ok=True)
  frames=[];trials=[];reference={}
  selected=[cohort[rank]]
  (ROOT/'fresh-selection.json').write_text(json.dumps({'cohort':cohort,'rank':rank,'subject':selected[0],'excluded':sorted(excluded),'rule':'first four eligible previously unseen subjects in archive order then lexicographic within archive'}))
  print('FRESH SELECTED',selected[0],'rank',rank,'cohort',cohort,flush=True)
  for subject in selected:
   for task in TASKS:
    source=f'mocap/aligned/{subject}/{task}/joint_center_positions.csv'
    rows=list(csv.DictReader(io.StringIO(mocap.read(source).decode('utf-8-sig'))))
    for cam in CAMERAS:
     stem=f'{subject}-{task}-{cam}';video,members,_=locations[subject];member=members[(subject,task,f'camera_{cam}.mp4')]
     filename=ROOT/(stem+'.mp4');filename.write_bytes(video.read(member))
     cap=cv2.VideoCapture(str(filename));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
     print('TRIAL',stem,'video frames',n,'mocap rows',len(rows),'fps',fps,flush=True)
     # Do not silently match streams with differing counts; require source-aligned 40 Hz frames.
     if n!=len(rows) or abs(fps-40)>.1:raise RuntimeError(f'Unverified synchronization {stem}: {n}/{len(rows)} @ {fps}')
     # Sequential decode of the entire trial; 40 Hz source, 10 Hz inference.
     for i in range(n):
      ok,img=cap.read()
      if not ok:raise RuntimeError(f'Decode failure {stem}/{i}')
      if i%4:continue
      expected=refs(rows[i])
      if not all(math.isfinite(v) for v in expected.values()):raise RuntimeError('Invalid reference')
      image=f'{stem}-{i}.jpg'
      if not cv2.imwrite(str(ROOT/image),img):raise RuntimeError('Image write failure')
      fid=f'{stem}-{i}'
      reference[fid]=expected
      frames.append(dict(id=fid,subject=subject,task=task,camera=cam,frame=i,sourceTime=i/40,image=image))
     cap.release();filename.unlink()
     trials.append(dict(subject=subject,task=task,camera=cam,sourceFrames=n))
  (ROOT/'manifest.json').write_text(json.dumps(dict(dataset='COMFI v4 DOI 10.5281/zenodo.17223909',split=split,subjects=selected,trials=trials,frames=frames),indent=2))
  (ROOT/'temporal-reference.json').write_text(json.dumps(reference,allow_nan=False))
  print('PREPARED TEMPORAL',len(frames),'frames',flush=True)
  
"""Extract a predetermined COMFI subset. Independent reference angles from
marker-based joint centers, not the evaluated pose-estimation software."""
import csv, io, json, math, os, pathlib, tempfile
from contextlib import ExitStack
import numpy as np
from comfi_recovery_archive import get_archive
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

ids=set('1012 1118 1508 1602 1847 2112 2198 2307 3361 4162 4216 4279 4509 4612 4665 4687'.split())
with get_archive('mocap.zip') as z:
 members=set(z.namelist())
 allids=sorted({p.split('/')[2] for p in members if p.startswith('mocap/aligned/') and p.endswith('joint_center_positions.csv')})
 print('available',allids)
 for subject in sorted(ids):
  for task in TASKS:
   path=f'mocap/aligned/{subject}/{task}/joint_center_positions.csv'
   rows=list(csv.DictReader(io.StringIO(z.read(path).decode('utf-8-sig'))))[::4]
   pts=np.array([[point(r,s+'_'+k) for k in ['Shoulder','Elbow','Wrist','Hip','Knee','Ankle'] for s in ['Left','Right']] for r in rows])
   np.savez_compressed(ROOT/(subject+'-'+task+'.npz'),points=pts)
for i in range(1,7):
 with get_archive(f'videos{i}.zip') as a:
  names={tuple(m.split('/')[-3:]) for m in a.namelist() if m.endswith('.mp4')}
  print('eligible',i,[s for s in allids if s not in ids and all(f'mocap/aligned/{s}/{t}/joint_center_positions.csv' in members and all((s,t,f'camera_{j}.mp4') in names for j in CAMERAS) for t in TASKS)])

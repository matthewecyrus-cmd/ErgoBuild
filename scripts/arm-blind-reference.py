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

with get_archive('mocap.zip') as z:
 for subject in ['4801','4827']:
  for task in TASKS:
   path=f'mocap/aligned/{subject}/{task}/joint_center_positions.csv'
   rows=list(csv.DictReader(io.StringIO(z.read(path).decode('utf-8-sig'))))
   angles=[refs(r) for r in rows[::4]]
   (ROOT/(subject+'-'+task+'.json')).write_text(json.dumps(dict(count=len(rows),angles=angles),allow_nan=False))

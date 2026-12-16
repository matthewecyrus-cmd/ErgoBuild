"""Artifact-only sequence regression, offline (uses future frames).
Subject-separated development experiment. Never train on evaluation labels.
Previously examined cohort; not independent validation nor release approval.
"""
from pathlib import Path
from collections import defaultdict, Counter
import json, math, importlib.util, statistics
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

p=Path(__file__).with_name('holdout-rtmw3d-learn.py')
spec=importlib.util.spec_from_file_location('metric',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
TRAIN={'1012','1118','1508','1602'}
TEST={'1847','2112','2198','2307'}
ROOT=Path('temporal-artifacts')
SOURCES=('motion_learned_smooth','motion_learned','video_raw','video_localfit','full_base','full_planar','motion_raw_rtm')
PRIMARY=SOURCES[0]
ANCHORS=('learned_anchor','rtmw3d_posecrop_pinhole','heavy_base')
OFFSETS=(-5,-3,-1,0,1,3,5)
def load():
 rows=[]; subjects=set()
 for p in sorted(ROOT.glob('RTMW3D-temporal-*/temporal-predictions.json')):
  data=json.loads(p.read_text()); ref=json.loads(p.with_name('temporal-reference.json').read_text())
  s=data['subjects'][0];assert data['subjects']==[s] and s in TRAIN|TEST and s not in subjects
  rr=data['rows'];assert len(rr)==len(ref)==len({r['id'] for r in rr}) and {r['id'] for r in rr}==set(ref)
  assert all(r['subject']==s and 'expected' not in r for r in rr)
  for r in rr:r['expected']=ref[r['id']]
  rows.extend(rr);subjects.add(s)
 assert TEST<=subjects and len(TRAIN&subjects)>=2,(subjects,TRAIN,TEST)
 assert len(rows)==len({r['id'] for r in rows})
 return rows,subjects
def group(r):return (r['subject'],r['task'],r['camera'])
def clip(k,v):
 return float(np.clip(v,0,180)) if k.endswith(m.UNSIGNED) else m.wrap(v)
def get(rs,i,k,n):
 if 0<=i<len(rs):return m.read_angle(rs[i],n,k)
 return None
def supported(rs,i,k):
 for n in SOURCES:
  v=get(rs,i,k,n)
  if v is not None:return v,'observed'
 # A missing frame may be interpolated only between actual measurements,
 # within 0.5 s on BOTH sides. No extrapolation or cross-trial filling.
 l=next(((j,get(rs,j,k,PRIMARY)) for j in range(i-1,max(-1,i-6),-1) if get(rs,j,k,PRIMARY) is not None),None)
 r=next(((j,get(rs,j,k,PRIMARY)) for j in range(i+1,min(i+6,len(rs))) if get(rs,j,k,PRIMARY) is not None),None)
 if l is None or r is None:return None,None
 a,b=l;ridx,c=r
 return clip(k,b+(i-a)/(ridx-a)*m.wrap(c-b)),'interpolated'
def feats(rs,i,k,a,kind):
 def rel(v):return m.wrap(v-a)/90 if v is not None else np.nan
 x=[a/90,math.sin(math.radians(a)),math.cos(math.radians(a)),float(kind=='interpolated')]
 # Joint-specific model disagreement and local motion trajectory.
 for off in OFFSETS:
  for n in SOURCES:x.append(rel(get(rs,i+off,k,n)))
 # Nearest anchor before and after, separately, never across trial boundaries.
 for direction in (-1,1):
  for n in ANCHORS:
   found=next(((abs(j-i),get(rs,j,k,n)) for j in range(i,i+direction*11,direction) if get(rs,j,k,n) is not None),None)
   x.extend([found[0]/10,rel(found[1])] if found else [np.nan,np.nan])
 # Context about other moving joints, without labels or task/view identity.
 for kk in m.KEYS:
  if kk==k:continue
  for n in (PRIMARY,'video_raw'):
   center=get(rs,i,kk,n);before=get(rs,i-3,kk,n);after=get(rs,i+3,kk,n)
   x.extend([center/90 if center is not None else np.nan,
             m.wrap(after-before)/90 if before is not None and after is not None else np.nan])
 return x
def examples(rows,k):
 trials=defaultdict(list)
 for r in rows:trials[group(r)].append(r)
 out=[]
 for rs in trials.values():
  rs.sort(key=lambda r:r['sourceTime']);assert all(abs(b['sourceTime']-a['sourceTime']-.1)<1e-5 for a,b in zip(rs,rs[1:]))
  for i,r in enumerate(rs):
   a,kind=supported(rs,i,k)
   if a is not None:out.append((r,a,kind,feats(rs,i,k,a,kind)))
 return out
def paired(rows,a,b,k):
 common=[r for r in rows if k in a.get(r['id'],{}) and k in b.get(r['id'],{}) and k in r['expected']]
 return {'n':len(common),'candidateMAE':statistics.mean(abs(m.wrap(a[r['id']][k]-r['expected'][k])) for r in common) if common else None,'baselineMAE':statistics.mean(abs(m.wrap(b[r['id']][k]-r['expected'][k])) for r in common) if common else None}
def trajectory_metrics(rows,pred,k):
 groups=defaultdict(list)
 for r in rows:groups[group(r)].append(r)
 velocities=[];peaks=[]
 for rr in groups.values():
  rr.sort(key=lambda r:r['sourceTime'])
  pairs=[(r,pred.get(r['id'],{}).get(k),r['expected'].get(k)) for r in rr]
  for (r,a,b),(s,c,d) in zip(pairs,pairs[1:]):
   dt=s['sourceTime']-r['sourceTime']
   if .099<=dt<=.101 and all(m.finite(v) for v in (a,b,c,d)):velocities.append(abs(m.wrap(c-a)-m.wrap(d-b))/dt)
  good=[(a,b) for _,a,b in pairs if m.finite(a) and m.finite(b)]
  if good:peaks.append(abs(max(abs(a) for a,b in good)-max(abs(b) for a,b in good)))
 return {'velocityMAE':statistics.mean(velocities) if velocities else None,'velocityPairs':len(velocities),'matchedPeakMAE':statistics.mean(peaks) if peaks else None}
def main():
 rows,subjects=load();train=[r for r in rows if r['subject'] in TRAIN];test=[r for r in rows if r['subject'] in TEST]
 assert set(r['subject'] for r in train).isdisjoint(r['subject'] for r in test)
 print('SEQUENCE SPLIT',sorted(subjects&TRAIN),len(train),sorted(subjects&TEST),len(test),flush=True)
 pred={n:{} for n in ('full_base',PRIMARY,'supported','sequence_residual')}
 for r in test:
  for n in ('full_base',PRIMARY):pred[n][r['id']]={k:v for k in m.KEYS if (v:=m.read_angle(r,n,k)) is not None}
 for k in m.KEYS:
  tr=[e for e in examples(train,k) if m.finite(e[0]['expected'].get(k))]
  te=examples(test,k);assert tr and te
  counts=Counter(group(r) for r,_,_,_ in tr)
  w=np.array([1/counts[group(r)] for r,_,_,_ in tr]);w*=len(w)/w.sum()
  x=np.asarray([f for _,_,_,f in tr]);y=np.asarray([m.wrap(r['expected'][k]-a) for r,a,_,_ in tr])
  model=HistGradientBoostingRegressor(loss='absolute_error',max_iter=150,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=8,learning_rate=.07,early_stopping=False,random_state=2026)
  model.fit(x,y,sample_weight=w)
  delta=model.predict(np.asarray([f for _,_,_,f in te]))
  for (r,a,kind,_),d in zip(te,delta):
   pred['supported'].setdefault(r['id'],{})[k]=a
   pred['sequence_residual'].setdefault(r['id'],{})[k]=clip(k,a+float(np.clip(d,-60,60)))
 report={'scope':'Exploratory frozen sequence regressor; previously examined test participants; no production authorization. Future-frame features require offline analysis.','trainSubjects':sorted(subjects&TRAIN),'testSubjects':sorted(subjects&TEST),'trainFrames':len(train),'testFrames':len(test),'methods':{}}
 for n,p in pred.items():
  overall={k:m.metrics(test,p,k) for k in m.KEYS}
  report['methods'][n]={'overall':overall,'bySubject':{s:{k:m.metrics([r for r in test if r['subject']==s],p,k) for k in m.KEYS} for s in sorted(TEST)},'pairedVsExistingMotion':{k:paired(test,p,pred[PRIMARY],k) for k in m.KEYS},'trajectory':{k:trajectory_metrics(test,p,k) for k in m.KEYS}}
  print('SEQUENCE',n,json.dumps({k:[round(v['mae'],2) if v['mae'] is not None else None,round(v['coverage'],3),round(v['p90'],2) if v['p90'] is not None else None,v['finalPass']] for k,v in overall.items()}),flush=True)
 Path('sequence-report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()

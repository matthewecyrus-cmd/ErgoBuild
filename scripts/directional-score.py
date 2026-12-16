"""Score predictions only after the browser has finished, never expose labels
to inference. Every sampled frame remains in the coverage denominator."""
import json,statistics,math,importlib.util
from pathlib import Path
ROOT=Path('benchmark-work')
spec=importlib.util.spec_from_file_location('learn',Path(__file__).with_name('holdout-rtmw3d-learn.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
d=json.loads((ROOT/'temporal-predictions.json').read_text())
ref=json.loads((ROOT/'temporal-reference.json').read_text())
rows=d['rows'];assert len(rows)==len(ref)==len({r['id'] for r in rows}) and {r['id'] for r in rows}==set(ref)
for r in rows:
 assert 'expected' not in r
 r['expected']=ref[r['id']]
names=('full_base','video_raw','full_reverse','heavy_forward','heavy_reverse','directional_fused','directional_smooth','motion_learned_smooth','motion_directional_1hz','motion_forward_dense','motion_directional_dense')
anchors=('full_base','video_raw','rtmw3d_posecrop_pinhole','learned_anchor','dense_anchor','motion_learned_smooth','motion_directional_dense')
def summary(rs,n):
 pred={r['id']:r['candidates'].get(n,{}) for r in rs}
 return {k:m.metrics(rs,pred,k) for k in m.KEYS}
def matched(rs,n,baseline):
 out={}
 for k in m.KEYS:
  pairs=[(m.read_angle(r,n,k),m.read_angle(r,baseline,k),r['expected'].get(k)) for r in rs]
  pairs=[(a,b,y) for a,b,y in pairs if all(m.finite(x) for x in (a,b,y))]
  out[k]={'n':len(pairs),'candidateMAE':statistics.mean(abs(m.wrap(a-y)) for a,b,y in pairs) if pairs else None,'baselineMAE':statistics.mean(abs(m.wrap(b-y)) for a,b,y in pairs) if pairs else None}
 return out
def motion_metrics(rs,n):
 # Frame-to-frame angular velocity error and trial peak angle error.
 out={}
 for k in m.KEYS:
  rates=[];peaks=[]
  for trial in d['trials']:
   t=[r for r in rs if (r['subject'],r['task'],r['camera'])==(trial['subject'],trial['task'],trial['camera'])]
   if not t:continue
   for a,b in zip(t,t[1:]):
    dt=b['sourceTime']-a['sourceTime']
    if not .099<=dt<=.101:continue
    p,q=m.read_angle(a,n,k),m.read_angle(b,n,k);x,y=a['expected'].get(k),b['expected'].get(k)
    if all(m.finite(v) for v in (p,q,x,y)):rates.append(abs(m.wrap(q-p)-m.wrap(y-x))/dt)
   # Peak absolute angle on identical available opportunities.
   ps=[(m.read_angle(r,n,k),r['expected'].get(k)) for r in t]
   ps=[(a,b) for a,b in ps if m.finite(a) and m.finite(b)]
   if ps:peaks.append(abs(max(abs(a) for a,b in ps)-max(abs(b) for a,b in ps)))
  out[k]={'velocityMAE_deg_per_s':statistics.mean(rates) if rates else None,'velocityPairs':len(rates),'peakAbsoluteAngleMAE':statistics.mean(peaks) if peaks else None}
 return out
report={'scope':'Development only: four independent causal-direction/model tracker passes, 10 Hz; fixed 2 Hz + adaptive independent 3D anchor proposals. Fixed previously trained angle correction; no new untouched subjects.','subjects':d['subjects'],'frames':len(rows),'anchorFrames':sum(r['anchorFrame'] for r in rows),'denseAnchorFrames':sum(r['denseAnchorFrame'] for r in rows),'allFrames':{},'anchorOnly':{}}
for n in names:
 overall=summary(rows,n)
 report['allFrames'][n]={'overall':overall,'pairedVsImage':matched(rows,n,'full_base'),'pairedVs1Hz':matched(rows,n,'motion_learned_smooth'),'motion':motion_metrics(rows,n),'taskView':{f'{t}/{c}':summary([r for r in rows if r['task']==t and r['camera']==c],n) for t,c in sorted({(r['task'],r['camera']) for r in rows})}}
 print('DIRECTIONAL',n,json.dumps({k:[round(v['mae'],2) if v['mae'] is not None else None,round(v['coverage'],3),round(v['p90'],2) if v['p90'] is not None else None] for k,v in overall.items()}),flush=True)
ar=[r for r in rows if r['anchorFrame']]
for n in anchors:report['anchorOnly'][n]=summary(ar,n)
(ROOT/'directional-report.json').write_text(json.dumps(report,indent=2,allow_nan=False))

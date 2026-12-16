"""Evaluate frozen candidate methods on NEW participants, without fitting.
Compare candidate accuracy and coverage on identical reference opportunities."""
import json, math, statistics
from pathlib import Path
d=json.loads(Path('benchmark-work/holdout-results.json').read_text())
assert (d['split']=='development' and set(d['subjects'])=={'1012','1118'}) or (d['split']=='development-expanded' and set(d['subjects'])=={'1012','1118','1508','1602'})
rows=d['rows'];names=['full_base','heavy_base','rtmw3d_pinhole','rtmw3d_crop-scale','rtmw3d_posecrop_pinhole','rtmw3d_posecrop_crop-scale','full_ik','rtmw3d_posecrop_ik','rtmw3d_posecrop_prior','rtmw3d_posecrop_prior_ik','fusion_prior_mean','fusion_prior_rtmfirst']
keys=sorted({k for r in rows for k in r['expected']})
def err(a,b):return (a-b+180)%360-180
def band(k,a):
 if k.endswith('Elbow'):return int(not 60<=a<=100)
 if k.endswith('Knee'):return 0 if a<30 else 1 if a<=60 else 2
 if k.endswith('Upper'):return 1 if -20<=a<=20 else 2 if a< -20 or a<=45 else 3 if a<=90 else 4
 if k=='trunkPitch':return 1 if a==0 else 2 if abs(a)<=20 else 3 if a<0 or a<=60 else 4
 if k=='trunkSide':return int(abs(a)>10)
 return None
def calc(rs,name,k):
 ref=[r for r in rs if k in r['expected']]
 pairs=[(r['candidates'].get(name,{}).get(k),r['expected'][k]) for r in ref]
 pairs=[(a,b) for a,b in pairs if a is not None and math.isfinite(a)]
 n=len(pairs);N=len(ref)
 if not N:return None
 errors=[err(a,b) for a,b in pairs];abs_e=sorted(map(abs,errors))
 bands=[(band(k,a),band(k,b)) for a,b in pairs if band(k,a) is not None]
 m=dict(reference=N,available=n,coverage=n/N,mae=statistics.mean(abs_e) if n else None,p90=abs_e[math.ceil(.9*n)-1] if n else None,bias=statistics.mean(errors) if n else None,within10=sum(e<=10 for e in abs_e)/n if n else None,bandAgreement=sum(a==b for a,b in bands)/len(bands) if bands else None,bandUnder=sum(a<b for a,b in bands)/len(bands) if bands else None)
 m['pilotPass']=bool(n and m['coverage']>=.95 and m['mae']<=7 and m['p90']<=15 and (m['bandAgreement'] is None or m['bandAgreement']>=.85))
 m['finalPass']=bool(n and m['coverage']>=.95 and m['mae']<=5 and m['p90']<=10 and (m['bandAgreement'] is None or m['bandAgreement']>=.85))
 return m
def summarize(rs,name):return {k:m for k in keys if (m:=calc(rs,name,k)) is not None}
report={'dataset':d['dataset'],'subjects':d['subjects'],'sampleCount':len(rows),'trials':d['trials'],'scope':'Development-only offline batch comparison; model-derived trial length priors use all sampled frames within each trial, not reference labels; no holdout or release claim. RTMW3D camera assumptions and confidence proxies are uncalibrated. No wrist/head/full scoring validation.','candidates':{}}
for name in names:
 overall=summarize(rows,name)
 report['candidates'][name]={'overall':overall,'bySubject':{s:summarize([r for r in rows if r['subject']==s],name) for s in d['subjects']},'byCamera':{str(c):summarize([r for r in rows if r['camera']==c],name) for c in sorted({r['camera'] for r in rows})},'byTask':{t:summarize([r for r in rows if r['task']==t],name) for t in sorted({r['task'] for r in rows})},'pilotPassCount':sum(m['pilotPass'] for m in overall.values()),'finalPassCount':sum(m['finalPass'] for m in overall.values())}
 # Paired comparison against RC1 raw full model. Count missing coverage separately.
 paired={}
 for k in keys:
  common=[r for r in rows if k in r['expected'] and k in r['candidates'].get(name,{}) and k in r['candidates'].get('full_base',{})]
  if common:paired[k]={'n':len(common),'baselineMAE':statistics.mean(abs(err(r['candidates']['full_base'][k],r['expected'][k])) for r in common),'candidateMAE':statistics.mean(abs(err(r['candidates'][name][k],r['expected'][k])) for r in common)}
 report['candidates'][name]['pairedVsFullRaw']=paired
 print('PAIRED',name,json.dumps(paired),flush=True)
 print('CANDIDATE',name,'pilot',report['candidates'][name]['pilotPassCount'],'final',report['candidates'][name]['finalPassCount'],json.dumps({k:[round(m['mae'],2) if m['mae'] is not None else None,round(m['coverage'],3),round(m['p90'],2) if m['p90'] is not None else None] for k,m in overall.items()}),flush=True)
report['inference']={model:{'detected':sum(r['quality'][model]['detected'] for r in rows),'accepted':sum(r['quality'][model]['accepted'] for r in rows),'medianMs':statistics.median(r['quality'][model]['elapsedMs'] for r in rows)} for model in ['full','heavy','rtmw3d','rtmw3d_posecrop']}
def diagnostic(rs):
 return {'frames':len(rs),'zeroPersons':sum(r['detectorDiagnostic']['personCount']==0 for r in rs),'multiplePersons':sum(r['detectorDiagnostic']['personCount']>1 for r in rs),'singlePerson':sum(r['detectorDiagnostic']['personCount']==1 for r in rs),'strictBox':sum(r['detectorDiagnostic']['strictBox'] for r in rs),'poseBox':sum(r['detectorDiagnostic']['poseBox'] for r in rs)}
report['detectorDiagnostic']={'overall':diagnostic(rows),'byTask':{t:diagnostic([r for r in rows if r['task']==t]) for t in sorted({r['task'] for r in rows})},'byCamera':{str(c):diagnostic([r for r in rows if r['camera']==c]) for c in sorted({r['camera'] for r in rows})}}
print('DETECTOR_DIAGNOSTIC',json.dumps(report['detectorDiagnostic']),flush=True)
print('DEVELOPMENT',d['subjects'],len(rows),report['inference'],flush=True)
Path('benchmark-work/holdout-report.json').write_text(json.dumps(report,indent=2))

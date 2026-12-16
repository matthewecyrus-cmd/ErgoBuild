"""One-shot independent evaluation. No fitting, selection or tuning on this cohort."""
import importlib.util,json,hashlib,statistics,math
from pathlib import Path
ROOT=Path('benchmark-work')
spec=importlib.util.spec_from_file_location('learn',Path(__file__).with_name('holdout-rtmw3d-learn.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
d=json.loads((ROOT/'holdout-results.json').read_text())
model_path=Path('frozen-development/learned-models.json')
bundle=json.loads(model_path.read_text())
assert d['split']=='independent-validation' and len(set(d['subjects']))==4
assert not set(d['subjects'])&m.DEVELOPMENT
assert set(bundle['subjects'])==m.DEVELOPMENT and bundle['schema']==1 and bundle['sources']==list(m.SOURCES)
assert bundle['status']=='experimental-development-only'
rows=d['rows'];assert len(rows)==288 and len({r['id'] for r in rows})==288
assert {r['subject'] for r in rows}==set(d['subjects'])
import numpy as np
coefs={k:np.array(bundle['models']['multimodel'][k]) for k in m.KEYS}
assert all(c.shape==(19,) and np.isfinite(c).all() for c in coefs.values())
pred={};parity=[]
for r in rows:
 q={}
 for k in m.KEYS:
  p=m.predict(r,k,'multimodel',coefs[k])
  if p is not None:
   q[k]=p
   parity.append({'mode':'multimodel','key':k,'candidates':r['candidates'],'expected':p})
 pred[r['id']]=q
def summary(rs,p):return {k:m.metrics(rs,p,k) for k in m.KEYS}
overall=summary(rows,pred)
report={'scope':'Independent participant validation on COMFI sampled frames; offline batch, not live video or workplace certification. Model frozen from run 49823135639. No fitting on validation labels.','subjects':d['subjects'],'sampleCount':len(rows),'modelSha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),'overall':overall,'baselines':{},'strata':{},'pairedVsFull':{}}
for name in ('full_base','heavy_base','rtmw3d_posecrop_pinhole','anchor'):
 report['baselines'][name]=summary(rows,m.baseline(rows,name))
for group in ('subject','task','camera'):
 report['strata'][group]={str(v):summary([r for r in rows if r[group]==v],pred) for v in sorted({r[group] for r in rows})}
for k in m.KEYS:
 common=[r for r in rows if k in r['expected'] and k in pred[r['id']] and m.read_angle(r,'full_base',k) is not None]
 report['pairedVsFull'][k]={'n':len(common),'baselineMAE':statistics.mean(abs(m.wrap(m.read_angle(r,'full_base',k)-r['expected'][k])) for r in common) if common else None,'learnedMAE':statistics.mean(abs(m.wrap(pred[r['id']][k]-r['expected'][k])) for r in common) if common else None}
report['allOverallGatesPassed']=all(v['finalPass'] for v in overall.values())
report['allStrataGatesPassed']=all(v['finalPass'] for groups in report['strata'].values() for angles in groups.values() for v in angles.values())
(ROOT/'independent-report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
(ROOT/'learned-parity.json').write_text(json.dumps(parity,allow_nan=False))
(ROOT/'learned-models.json').write_bytes(model_path.read_bytes())
print('INDEPENDENT',json.dumps(overall),flush=True)
print('INDEPENDENT GATES',report['allOverallGatesPassed'],report['allStrataGatesPassed'],flush=True)

"""Freeze a per-angle candidate selection using ONLY the completed development
artifact. The independent verification data must not have been retrieved yet.
"""
import importlib.util,json,math,hashlib
from pathlib import Path
spec=importlib.util.spec_from_file_location("learn",Path(__file__).with_name("holdout-rtmw3d-learn.py"))
learn=importlib.util.module_from_spec(spec);spec.loader.exec_module(learn)
DEV=Path('development-evidence');OUT=Path('frozen-evidence');OUT.mkdir(exist_ok=True)
def load(name):return json.loads((DEV/name).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cost(m):
 if not m['reference']:return None
 if not m['available']:return 180.
 return m['mae']+.25*m['p90']+180*(1-m['coverage'])+20*(1-(m['bandAgreement'] if m['bandAgreement'] is not None else 1))
d=load('holdout-results.json');report=load('learned-report.json');bundle=load('learned-models.json')
assert d['split']=='development-expanded' and set(d['subjects'])==learn.DEVELOPMENT
assert set(report['subjects'])==learn.DEVELOPMENT and set(bundle['subjects'])==learn.DEVELOPMENT
assert bundle['schema']==1 and bundle['status']=='experimental-development-only' and tuple(bundle['sources'])==learn.SOURCES
rows=d['rows'];assert len(rows)==report['sampleCount']==288 and len({r['id'] for r in rows})==288
baselines=('anchor','full_base','heavy_base','rtmw3d_posecrop_pinhole','fusion_prior_mean')
groups=('subject','task','camera')
preds={name:learn.baseline(rows,name) for name in baselines}
choices={};details={}
for key in learn.KEYS:
 scores={}
 for name in baselines+learn.MODES:
  group_costs={}
  for group in groups:
   if name in baselines:
    ms=[learn.metrics([r for r in rows if r[group]==value],preds[name],key) for value in sorted({r[group] for r in rows})]
   else:
    experiment=report['experiments'][name+'_leave_'+group+'_out']
    ms=[fold['metrics'][key] for fold in experiment['folds']]
   costs=[c for m in ms if (c:=cost(m)) is not None]
   if not costs:raise ValueError('No reference opportunities')
   group_costs[group]=max(costs)
  if name in learn.MODES:
   coefs=bundle['models'].get(name,{}).get(key)
   if not coefs or len(coefs)!=(2 if name=='affine' else 19) or not all(math.isfinite(x) for x in coefs):continue
  scores[name]={'score':sum(group_costs.values())/len(groups),'worstFoldCosts':group_costs}
 # Deterministic tie break follows predeclared order, with anchor first.
 choices[key]=min(scores,key=lambda n:scores[n]['score'])
 details[key]=scores
 print('FROZEN_CHOICE',key,choices[key],json.dumps(scores[choices[key]]),flush=True)
frozen={'schema':1,'status':'frozen-for-independent-research-verification','developmentRun':49823135639,'developmentCommit':'3512fc930cc7173365a954e1344f0d0c828a4515','developmentSubjects':sorted(learn.DEVELOPMENT),'selectionRule':'Per angle: mean of worst fold costs across subject/task/camera. Cost = MAE + 0.25*P90 + 180*(1-coverage) + 20*(1-bandAgreement), absent band agreement omitted. No verification inputs.','choices':choices,'selectionDetails':details,'developmentArtifactHashes':{n:sha(DEV/n) for n in ('learned-models.json','learned-report.json','holdout-results.json','model-sha256.txt')},'bundle':bundle}
(OUT/'frozen.json').write_text(json.dumps(frozen,indent=2,allow_nan=False))
(OUT/'model-sha256.txt').write_bytes((DEV/'model-sha256.txt').read_bytes())
(OUT/'frozen.sha256').write_text(sha(OUT/'frozen.json')+'  frozen.json\n')
print('FROZEN_SHA256',sha(OUT/'frozen.json'),flush=True)

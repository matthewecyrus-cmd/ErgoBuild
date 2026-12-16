"""Freeze a subject-grouped temporal model, then evaluate untouched COMFI subjects.
No task/camera/subject ID or mocap label enters the predictor. Offline future
frames are permitted; not a live or production release.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse, hashlib, importlib.util, json, math, statistics
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('sequence',HERE/'sequence-context-benchmark.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
m=s.m
DEV=s.TRAIN
SEEN=s.TRAIN|s.TEST
ROOT=Path('frozen-sequence')
CANDIDATES=('original','expanded_shallow','expanded_deep')
EXTRA=('full_image','full_hybrid','full_calibrated','heavy_image','heavy_hybrid','heavy_planar','heavy_calibrated','rtmw3d_posecrop_ik','rtmw3d_posecrop_prior')
DIRECT=(*s.SOURCES[:-1],'motion_raw_rtm','full_hybrid','full_image','learned_anchor','heavy_base','rtmw3d_posecrop_pinhole')
# Exclude planar-only angles from independent depth support.
DIRECT=tuple(n for n in DIRECT if n!='full_planar')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False))
def get(rs,i,k,n):return s.get(rs,i,k,n)
def read_rows(path):
 d=json.loads(Path(path).read_text());rows=d['rows']
 assert len(d['subjects'])==1 and all(r['subject']==d['subjects'][0] and 'expected' not in r for r in rows)
 assert len(rows)==len({r['id'] for r in rows})
 return rows,d['subjects'][0]
def attach(rows,ref_path):
 reference=json.loads(Path(ref_path).read_text())
 assert {r['id'] for r in rows}==set(reference)
 return [{**r,'expected':reference[r['id']]} for r in rows]
def direct(rs,i,k):
 for n in DIRECT:
  q=get(rs,i,k,n)
  if q is not None:return q
 return None
def support(rs,i,k,candidate):
 if candidate=='original':return s.supported(rs,i,k)
 a=direct(rs,i,k)
 if a is not None:return a,'observed'
 # Wider but strictly bounded two-sided bracket: max 1 second each side.
 l=next(((j,v) for j in range(i-1,max(-1,i-11),-1) if (v:=direct(rs,j,k)) is not None),None)
 r=next(((j,v) for j in range(i+1,min(len(rs),i+11)) if (v:=direct(rs,j,k)) is not None),None)
 if l is None or r is None:return None,None
 j,a=l;h,b=r
 return s.clip(k,a+(i-j)/(h-j)*m.wrap(b-a)),'interpolated'
def feature(rs,i,k,a,kind,candidate):
 x=s.feats(rs,i,k,a,kind)
 if candidate=='original':return x
 def rel(v):return m.wrap(v-a)/90 if v is not None else np.nan
 # Additional geometry hypotheses, sparse anchors, and wider motion window.
 for off in (-10,-5,-2,0,2,5,10):
  for n in EXTRA:x.append(rel(get(rs,i+off,k,n)))
 for off in (-10,-8,8,10):
  for n in ('motion_learned_smooth','video_raw','full_base'):x.append(rel(get(rs,i+off,k,n)))
 for n in ('motion_learned_smooth','video_raw','full_base','full_hybrid'):
  for direction in (-1,1):
   q=[v for j in range(i,i+direction*11,direction) if (v:=get(rs,j,k,n)) is not None]
   x.extend([len(q)/11,rel(q[0]) if q else np.nan,rel(q[-1]) if q else np.nan,
             float(np.median([rel(v) for v in q])) if q else np.nan])
 # Other angles at a longer time scale make tracking ambiguity explicit.
 for kk in m.KEYS:
  if kk==k:continue
  for off in (-10,0,10):
   v=get(rs,i+off,kk,'motion_learned_smooth');x.append(v/90 if v is not None else np.nan)
 return x
def examples(rows,k,candidate):
 groups=defaultdict(list)
 for r in rows:groups[s.group(r)].append(r)
 out=[]
 for rr in groups.values():
  rr.sort(key=lambda r:r['sourceTime'])
  assert all(abs(b['sourceTime']-a['sourceTime']-.1)<1e-5 for a,b in zip(rr,rr[1:]))
  for i,r in enumerate(rr):
   a,kind=support(rr,i,k,candidate)
   if a is not None:out.append((r,a,kind,feature(rr,i,k,a,kind,candidate)))
 return out
def fit(ex,k,candidate):
 e=[(r,a,f) for r,a,_,f in ex if m.finite(r['expected'].get(k))]
 assert e and len({r['subject'] for r,_,_ in e})>=2
 counts=Counter(s.group(r) for r,_,_ in e)
 w=np.array([1/counts[s.group(r)] for r,_,_ in e]);w*=len(w)/w.sum()
 cfg={'original':(150,15,40,8,.07),'expanded_shallow':(150,11,55,12,.07),'expanded_deep':(170,23,35,12,.055)}[candidate]
 it,leaves,minimum,l2,lr=cfg
 reg=HistGradientBoostingRegressor(loss='absolute_error',max_iter=it,max_leaf_nodes=leaves,min_samples_leaf=minimum,l2_regularization=l2,learning_rate=lr,early_stopping=False,random_state=2026)
 reg.fit(np.array([f for _,_,f in e]),np.array([m.wrap(r['expected'][k]-a) for r,a,_ in e]),sample_weight=w)
 return reg
def predict(ex,k,reg):
 if not ex:return {}
 deltas=reg.predict(np.array([f for _,_,_,f in ex]))
 return {r['id']:{k:s.clip(k,a+float(np.clip(d,-60,60)))} for (r,a,_,_),d in zip(ex,deltas)}
def merge(a,b):
 for fid,vals in b.items():a.setdefault(fid,{}).update(vals)
def baselines(rows):
 return {n:{r['id']:{k:v for k in m.KEYS if (v:=m.read_angle(r,n,k)) is not None} for r in rows} for n in ('full_base',s.PRIMARY)}
def summarize(rows,preds):
 out={}
 for n,p in preds.items():
  overall={k:m.metrics(rows,p,k) for k in m.KEYS}
  out[n]={'overall':overall,'bySubject':{sub:{k:m.metrics([r for r in rows if r['subject']==sub],p,k) for k in m.KEYS} for sub in sorted({r['subject'] for r in rows})},'byTaskView':{f'{t}/{c}':{k:m.metrics([r for r in rows if r['task']==t and r['camera']==c],p,k) for k in m.KEYS} for t,c in sorted({(r['task'],r['camera']) for r in rows})},'pairedVsPriorMotion':{k:s.paired(rows,p,preds[s.PRIMARY],k) for k in m.KEYS},'trajectory':{k:s.trajectory_metrics(rows,p,k) for k in m.KEYS}}
  print('FROZEN_METRICS',n,json.dumps({k:[round(v['mae'],2) if v['mae'] is not None else None,round(v['coverage'],3) if v['coverage'] is not None else None,round(v['p90'],2) if v['p90'] is not None else None,v['finalPass']] for k,v in overall.items()}),flush=True)
 return out
def train():
 rows_by_sub={};hashes={};asset_hash=set()
 for p in sorted(Path('temporal-artifacts').glob('RTMW3D-temporal-*/temporal-predictions.json')):
  rows,sub=read_rows(p);assert sub in SEEN and sub not in rows_by_sub
  asset_hash.add(p.with_name('model-sha256.txt').read_text())
  hashes[sub]={'prediction':sha(p),'reference':sha(p.with_name('temporal-reference.json'))}
  rows_by_sub[sub]=attach(rows,p.with_name('temporal-reference.json'))
 assert set(rows_by_sub)==SEEN and len(asset_hash)==1
 train_rows=[r for sub in sorted(DEV) for r in rows_by_sub[sub]]
 old_eval=[r for sub in sorted(s.TEST) for r in rows_by_sub[sub]]
 choices={};models={};cv={};old_pred=baselines(old_eval);old_pred['frozen_sequence']={};old_pred['original_four_train']={}
 for k in m.KEYS:
  scores={};all_ex={}
  for cand in CANDIDATES:
   ex=examples(train_rows,k,cand);all_ex[cand]=ex;folds={}
   for sub in sorted(DEV):
    reg=fit([e for e in ex if e[0]['subject']!=sub],k,cand)
    p=predict([e for e in ex if e[0]['subject']==sub],k,reg)
    metrics=m.metrics(rows_by_sub[sub],p,k)
    assert metrics['mae'] is not None and metrics['p90'] is not None
    folds[sub]=metrics
   # Fixed, dev-only selection; balance precision and missingness, no held-out labels.
   cost=statistics.mean(v['mae']+.15*v['p90']+20*(1-v['coverage']) for v in folds.values())
   scores[cand]={'cost':cost,'folds':folds}
  chosen=min(CANDIDATES,key=lambda c:scores[c]['cost']);choices[k]=chosen;cv[k]=scores
  models[k]=fit(all_ex[chosen],k,chosen)
  original=fit(all_ex['original'],k,'original')
  merge(old_pred['frozen_sequence'],predict(examples(old_eval,k,chosen),k,models[k]))
  merge(old_pred['original_four_train'],predict(examples(old_eval,k,'original'),k,original))
  print('FROZEN_SELECT',k,chosen,json.dumps({c:round(v['cost'],3) for c,v in scores.items()}),flush=True)
 ROOT.mkdir(exist_ok=True);joblib.dump(models,ROOT/'models.joblib',compress=3)
 (ROOT/'model-sha256.txt').write_text(next(iter(asset_hash)))
 dump(ROOT/'freeze.json',{'schema':1,'trainingSubjects':sorted(DEV),'excludedFromFresh':sorted(SEEN),'trainFrames':len(train_rows),'choices':choices,'modelSHA256':sha(ROOT/'models.joblib'),'codeSHA256':sha(__file__),'featureBaseSHA256':sha(HERE/'sequence-context-benchmark.py'),'dataHashes':{sub:hashes[sub] for sub in sorted(DEV)},'cv':cv,'scope':'offline experimental; selection limited to leave-one-development-subject-out folds'})
 dump(ROOT/'development-report.json',{'previouslyExaminedSubjects':sorted(s.TEST),'frames':len(old_eval),'methods':summarize(old_eval,old_pred)})
 print('FROZEN_MODEL_SHA256',sha(ROOT/'models.joblib'),flush=True)
def infer():
 meta=json.loads((ROOT/'freeze.json').read_text())
 assert meta['trainingSubjects']==sorted(DEV) and meta['excludedFromFresh']==sorted(SEEN)
 assert meta['modelSHA256']==sha(ROOT/'models.joblib') and meta['codeSHA256']==sha(__file__) and meta['featureBaseSHA256']==sha(HERE/'sequence-context-benchmark.py')
 assert (ROOT/'model-sha256.txt').read_text()==Path('benchmark-work/model-sha256.txt').read_text()
 path=Path('benchmark-work/temporal-predictions.json');rows,sub=read_rows(path)
 sel=json.loads(Path('benchmark-work/fresh-selection.json').read_text())
 assert len(sel['cohort'])==len(set(sel['cohort']))==4 and not set(sel['cohort'])&SEEN and sub==sel['subject']==sel['cohort'][sel['rank']]
 assert sel['excluded']==sorted(SEEN)
 models=joblib.load(ROOT/'models.joblib');pred=baselines(rows);pred['frozen_sequence']={}
 for k in m.KEYS:
  merge(pred['frozen_sequence'],predict(examples(rows,k,meta['choices'][k]),k,models[k]))
 # Only now may a separate command open the synchronized reference.
 dump('benchmark-work/fresh-predictions.json',{'subject':sub,'cohort':sel['cohort'],'rank':sel['rank'],'modelSHA256':meta['modelSHA256'],'sourceSHA256':sha(path),'choices':meta['choices'],'predictions':pred})
 print('BLIND_FRESH_PREDICTIONS',sub,len(rows),meta['modelSHA256'],flush=True)
def score_dirs(paths,output):
 rows=[];pred={};cohort=None;models=set();ranks=set()
 for d in paths:
  d=Path(d);p=json.loads((d/'fresh-predictions.json').read_text());sel=json.loads((d/'fresh-selection.json').read_text());rr,sub=read_rows(d/'temporal-predictions.json')
  assert p['modelSHA256'] and p['sourceSHA256']==sha(d/'temporal-predictions.json')
  assert sub==p['subject']==sel['subject'] and p['cohort']==sel['cohort'] and p['rank']==sel['rank'] and p['rank'] not in ranks
  assert len(p['cohort'])==len(set(p['cohort']))==4 and not set(p['cohort'])&SEEN and sel['excluded']==sorted(SEEN)
  if cohort is None:cohort=p['cohort']
  assert p['cohort']==cohort
  ranks.add(p['rank']);models.add(p['modelSHA256']);ids={r['id'] for r in rr}
  for n,pp in p['predictions'].items():
   assert set(pp)<=ids
   merge(pred.setdefault(n,{}),pp)
  rows.extend(attach(rr,d/'temporal-reference.json'))
 assert len(models)==1 and len(rows)==len({r['id'] for r in rows})
 if len(paths)>1:assert ranks==set(range(4)) and {r['subject'] for r in rows}==set(cohort)
 dump(output,{'scope':'untouched COMFI subjects, offline motion; same dataset/tasks/camera configurations, NOT independent field-site validation','cohort':cohort,'scoredSubjects':sorted({r['subject'] for r in rows}),'frames':len(rows),'modelSHA256':next(iter(models)),'methods':summarize(rows,pred)})
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=('train','infer','score','aggregate'));args=a.parse_args()
 if args.mode=='train':train()
 elif args.mode=='infer':infer()
 elif args.mode=='score':score_dirs([Path('benchmark-work')],'benchmark-work/fresh-report.json')
 else:
  paths=sorted(Path('fresh-artifacts').glob('fresh-temporal-*'));assert len(paths)==4
  score_dirs(paths,'fresh-validation-report.json')

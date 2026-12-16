"""Prespecified secondary comparison: expand training from four to eight
previously examined participants, keeping the exact locked model architecture.
No fresh participants or labels are used for training or configuration.
Primary untouched evaluation remains the original four-subject model.
"""
from pathlib import Path
import argparse,importlib.util,json,statistics,joblib
p=Path(__file__).with_name('frozen-sequence-validation.py')
spec=importlib.util.spec_from_file_location('frozen',p);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
m=f.m;s=f.s
ROOT=Path('expanded-sequence')
def original():
 meta=json.loads((f.ROOT/'freeze.json').read_text())
 assert meta['modelSHA256']==f.sha(f.ROOT/'models.joblib')
 assert meta['codeSHA256']==f.sha(Path(__file__).with_name('frozen-sequence-validation.py'))
 assert meta['featureBaseSHA256']==f.sha(Path(__file__).with_name('sequence-context-benchmark.py'))
 return meta
def train():
 prior=original()
 dev={};hashes={}
 for p in sorted(Path('temporal-artifacts').glob('RTMW3D-temporal-*/temporal-predictions.json')):
  rr,sub=f.read_rows(p);assert sub in f.SEEN and sub not in dev
  assert p.with_name('model-sha256.txt').read_text()==(f.ROOT/'model-sha256.txt').read_text()
  ref=p.with_name('temporal-reference.json')
  hashes[sub]={'prediction':f.sha(p),'reference':f.sha(ref)}
  if sub in f.DEV:assert hashes[sub]==prior['dataHashes'][sub]
  dev[sub]=f.attach(rr,ref)
 assert set(dev)==f.SEEN
 rows=[r for sub in sorted(dev) for r in dev[sub]]
 diagnostic=[r for sub in sorted(s.TEST) for r in dev[sub]]
 models={};cvpred={}
 # Fixed model choices from prior training, no new architecture search.
 for k in m.KEYS:
  c=prior['choices'][k]
  ex=f.examples(rows,k,c);models[k]=f.fit(ex,k,c)
  # Previously examined subjects only; upstream anchor fitting excluded them.
  for sub in sorted(s.TEST):
   tr=[q for q in ex if q[0]['subject']!=sub];te=[q for q in ex if q[0]['subject']==sub]
   f.merge(cvpred,f.predict(te,k,f.fit(tr,k,c)))
  print('EXPANDED_TRAINED',k,'config',c,flush=True)
 ROOT.mkdir(exist_ok=True);joblib.dump(models,ROOT/'models.joblib',compress=3)
 (ROOT/'model-sha256.txt').write_text((f.ROOT/'model-sha256.txt').read_text())
 meta={'scope':'prespecified secondary offline comparison; all eight previously examined subjects used for training','trainingSubjects':sorted(f.SEEN),'trainingFrames':len(rows),'choices':prior['choices'],'priorModelSHA256':prior['modelSHA256'],'modelSHA256':f.sha(ROOT/'models.joblib'),'codeSHA256':f.sha(__file__),'featureCodeSHA256':prior['codeSHA256'],'featureBaseSHA256':prior['featureBaseSHA256'],'dataHashes':hashes}
 f.dump(ROOT/'freeze.json',meta)
 pred=f.baselines(diagnostic);pred['expanded_leave_one_examined_subject_out']=cvpred
 f.dump(ROOT/'diagnostic-report.json',{'scope':'Previously examined four participants, each excluded from its sequence fit and prior upstream anchor fit; not an untouched validation.','frames':len(diagnostic),'methods':f.summarize(diagnostic,pred)})
 print('EXPANDED_FROZEN',meta['trainingFrames'],meta['modelSHA256'],flush=True)
def evaluate():
 prior=original();meta=json.loads((ROOT/'freeze.json').read_text())
 assert meta['trainingSubjects']==sorted(f.SEEN) and meta['choices']==prior['choices']
 assert meta['priorModelSHA256']==prior['modelSHA256'] and meta['modelSHA256']==f.sha(ROOT/'models.joblib')
 assert meta['codeSHA256']==f.sha(__file__) and meta['featureCodeSHA256']==prior['codeSHA256'] and meta['featureBaseSHA256']==prior['featureBaseSHA256']
 models=joblib.load(ROOT/'models.joblib')
 paths=sorted(Path('fresh-artifacts').glob('fresh-temporal-*'));assert len(paths)==4
 rows=[];refs=[];ranks=set();cohort=None;pred={}
 for d in paths:
  rr,sub=f.read_rows(d/'temporal-predictions.json')
  sel=json.loads((d/'fresh-selection.json').read_text());orig=json.loads((d/'fresh-predictions.json').read_text())
  assert orig['sourceSHA256']==f.sha(d/'temporal-predictions.json') and orig['modelSHA256']==prior['modelSHA256'] and orig['choices']==prior['choices']
  assert (d/'model-sha256.txt').read_text()==(ROOT/'model-sha256.txt').read_text()
  assert sub==sel['subject']==orig['subject'] and sel['rank']==orig['rank'] and sel['rank'] not in ranks
  assert len(sel['cohort'])==len(set(sel['cohort']))==4 and not set(sel['cohort'])&f.SEEN and sel['excluded']==sorted(f.SEEN)
  assert orig['cohort']==sel['cohort'] and sub==sel['cohort'][sel['rank']]
  if cohort is None:cohort=sel['cohort']
  assert sel['cohort']==cohort
  ranks.add(sel['rank']);ids={r['id'] for r in rr}
  for n,q in orig['predictions'].items():
   assert set(q)<=ids
   f.merge(pred.setdefault(n,{}),q)
  for k in m.KEYS:
   f.merge(pred.setdefault('expanded_eight_train',{}),f.predict(f.examples(rr,k,meta['choices'][k]),k,models[k]))
  rows.extend(rr);refs.append((rr,d/'temporal-reference.json'))
 assert ranks==set(range(4)) and len(rows)==len({r['id'] for r in rows}) and {r['subject'] for r in rows}==set(cohort)
 # References are never opened until both fixed sets of predictions exist.
 labeled=[r for rr,path in refs for r in f.attach(rr,path)]
 report={'scope':'Prespecified secondary comparison; primary remains locked four-subject model. Same untouched COMFI cohort, no field-site validation or release approval.','cohort':cohort,'frames':len(rows),'primarySHA256':prior['modelSHA256'],'secondarySHA256':meta['modelSHA256'],'methods':f.summarize(labeled,pred),'pairedExpandedVsPrimary':{k:s.paired(labeled,pred['expanded_eight_train'],pred['frozen_sequence'],k) for k in m.KEYS}}
 f.dump('expanded-sequence-validation.json',report)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=('train','evaluate'));args=a.parse_args()
 if args.mode=='train':train()
 else:evaluate()

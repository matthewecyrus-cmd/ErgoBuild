"""Score previously frozen predictions against reference angles. No fitting."""
import importlib.util,json,hashlib,math,random,statistics,os
from pathlib import Path
spec=importlib.util.spec_from_file_location("learn",Path(__file__).with_name("holdout-rtmw3d-learn.py"))
learn=importlib.util.module_from_spec(spec);spec.loader.exec_module(learn)
root=Path('benchmark-work');fpath=Path('frozen-evidence/frozen.json')
frozen=json.loads(fpath.read_text())
d=json.loads((root/'verification-predictions.json').read_text())
refpath=Path('verification-private/reference.json');ref=json.loads(refpath.read_text())
assert frozen['status']=='frozen-for-independent-research-verification'
assert d['split']==ref['split']=='verification' and set(d['subjects'])==set(ref['subjects'])
assert len(set(ref['subjects']))==4 and not set(ref['subjects'])&set(frozen['developmentSubjects'])
rows=ref['frames'];assert len(rows)==288
index={r['id']:r for r in d['rows']};assert len(index)==len(rows) and set(index)=={r['id'] for r in rows}
assert all(index[r['id']]['subject']==r['subject'] for r in rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def summaries(rs,p):return {k:learn.metrics(rs,p,k) for k in learn.KEYS}
def bootstrap(rs,p,key):
 # Descriptive worker-cluster bootstrap; only four workers, not a certification CI.
 grouped={s:[r for r in rs if r['subject']==s and key in r['expected']] for s in ref['subjects']}
 grouped={s:g for s,g in grouped.items() if g}
 if len(grouped)<2:return None
 rng=random.Random(8211);mae=[];coverage=[]
 ids=sorted(grouped)
 for _ in range(1000):
  sample=[r for s in rng.choices(ids,k=len(ids)) for r in grouped[s]]
  m=learn.metrics(sample,p,key)
  coverage.append(m['coverage'])
  if m['mae'] is not None:mae.append(m['mae'])
 def pct(a):
  if not a:return None
  a=sorted(a);return [a[math.floor(.025*(len(a)-1))],a[math.ceil(.975*(len(a)-1))]]
 return {'mae95':pct(mae),'coverage95':pct(coverage),'workers':len(ids),'resamples':1000}
report={'scope':'Independent COMFI research verification of frozen offline batch candidates; four workers, two cameras, three tasks, no head/wrist or human-rated full scores. Not external product certification.','subjects':ref['subjects'],'developmentSubjects':frozen['developmentSubjects'],'sampleCount':len(rows),'choices':frozen['choices'],'frozenSHA256':sha(fpath),'referenceSHA256':sha(refpath),'predictionSHA256':sha(root/'verification-predictions.json'),'candidates':{}}
for name in ('selected','anchor','full_base','heavy_base','rtmw3d_posecrop_pinhole'):
 pred={r['id']:index[r['id']]['candidates'][name] for r in rows}
 overall=summaries(rows,pred)
 grouped={group:{str(v):summaries([r for r in rows if r[group]==v],pred) for v in sorted({r[group] for r in rows})} for group in ('subject','task','camera')}
 strict={}
 for k,m in overall.items():
  relevant=[g[k] for group in ('task','camera') for g in grouped[group].values() if g[k]['reference']]
  strict[k]=bool(m['finalPass'] and relevant and all(x['finalPass'] for x in relevant))
  print('VERIFIED',name,k,json.dumps({'mae':m['mae'],'p90':m['p90'],'coverage':m['coverage'],'bias':m['bias'],'bandAgreement':m['bandAgreement'],'overallPass':m['finalPass'],'taskViewPass':strict[k]}),flush=True)
 report['candidates'][name]={'overall':overall,'grouped':grouped,'strictTaskViewPass':strict,'overallPassCount':sum(m['finalPass'] for m in overall.values()),'strictPassCount':sum(strict.values())}
 if name=='selected':report['candidates'][name]['workerClusterBootstrap']={k:bootstrap(rows,pred,k) for k in learn.KEYS}
selected=report['candidates']['selected']
report['allTenOverallPassed']=selected['overallPassCount']==10
report['allTenTaskViewPassed']=selected['strictPassCount']==10
report['releaseApproved']=False
(root/'verification-report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print('VERIFICATION_GATE',json.dumps({k:report[k] for k in ('allTenOverallPassed','allTenTaskViewPassed','releaseApproved')}),flush=True)
if os.environ.get('GITHUB_STEP_SUMMARY'):
 with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
  f.write('# Independent research verification\n\n')
  f.write('Selected candidate: %d/10 overall, %d/10 across tasks and cameras. Production release remains unapproved.\n\n'%(selected['overallPassCount'],selected['strictPassCount']))
  f.write('| Angle | MAE ° | P90 ° | Availability | Overall gate | Task/view gate |\n|---|---:|---:|---:|---|---|\n')
  for k,m in selected['overall'].items():
   fmt=lambda x:'—' if x is None else f'{x:.2f}'
   f.write(f"| {k} | {fmt(m['mae'])} | {fmt(m['p90'])} | {fmt(100*m['coverage']) if m['coverage'] is not None else '—'}% | {'PASS' if m['finalPass'] else 'FAIL'} | {'PASS' if selected['strictTaskViewPass'][k] else 'FAIL'} |\n")

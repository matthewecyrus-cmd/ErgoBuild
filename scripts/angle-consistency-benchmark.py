"""Development-only angle consistency and robust ensemble ablation.
No fresh holdout data is downloaded, read or used. The fixed upstream anchor
model used all four development subjects; these folds are selection folds,
not independent end-to-end validation. The older four subjects are diagnostic.
"""
from pathlib import Path
from collections import Counter
import importlib.util,json,math,statistics
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
p=Path(__file__).with_name('frozen-sequence-validation.py')
spec=importlib.util.spec_from_file_location('frozen',p);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
m=f.m;s=f.s
METHODS=('frozen_hgb','extra_trees','equal_blend')
def fit_extra(ex,k):
 tr=[(r,a,x) for r,a,_,x in ex if m.finite(r['expected'].get(k))]
 assert len({r['subject'] for r,_,_ in tr})>=2
 counts=Counter(s.group(r) for r,_,_ in tr)
 weights=np.array([1/counts[s.group(r)] for r,_,_ in tr]);weights*=len(weights)/weights.sum()
 x=np.nan_to_num(np.asarray([x for _,_,x in tr]),nan=-9.)
 y=np.asarray([m.wrap(r['expected'][k]-a) for r,a,_ in tr])
 model=ExtraTreesRegressor(n_estimators=80,max_leaf_nodes=96,min_samples_leaf=35,max_features=.7,n_jobs=2,random_state=2026)
 model.fit(x,y,sample_weight=weights)
 return model
def predict_extra(ex,k,model):
 if not ex:return {}
 d=model.predict(np.nan_to_num(np.asarray([x for _,_,_,x in ex]),nan=-9.))
 return {r['id']:{k:s.clip(k,a+float(np.clip(v,-60,60)))} for (r,a,_,_),v in zip(ex,d)}
def blend(a,b,k):
 assert set(a)==set(b)
 return {i:{k:s.clip(k,q[k]+.5*m.wrap(b[i][k]-q[k]))} for i,q in a.items()}
def feasible(e,p):
 # For an arm vector u, e=acos(down.u); p=abs(atan2(forward.u,down.u)).
 # If down.u is positive, p<=e<=90; if negative, 90<=e<=p.
 # At exactly lateral orientation the sagittal angle can be undefined.
 return (0<=p<=e<=90) or (90<=e<=p<=180)
def project(e,signed_p,we,wp):
 p=abs(signed_p)
 if feasible(e,p):return e,signed_p
 # Project onto each closed triangle, first clamping to its bounding
 # square. If the clamped point violates the ordering, project onto
 # the diagonal using the weighted mean and clamp to the diagonal.
 t=(we*e+wp*p)/(we+wp)
 low=(min(90,e),min(90,p))
 high=(max(90,e),max(90,p))
 if low[1]>low[0]:low=(min(90,t),)*2
 if high[1]<high[0]:high=(max(90,t),)*2
 a,b=min((low,high),key=lambda q:we*(q[0]-e)**2+wp*(q[1]-p)**2)
 return a,(-b if signed_p<0 else b)
def project_all(pred,weights):
 out={i:dict(q) for i,q in pred.items()};counts=Counter()
 for q in out.values():
  for side in ('left','right'):
   e=side+'Elevation';p=side+'Upper'
   if e not in q or p not in q:continue
   if not feasible(q[e],abs(q[p])):
    q[e],q[p]=project(q[e],q[p],weights[e],weights[p]);counts[side]+=1
 return out,dict(counts)
def selftest():
 for e in range(0,181,5):
  for p in range(-180,181,5):
   a,b=project(e,p,1.,2.)
   assert feasible(a,abs(b))
   if feasible(e,abs(p)):assert (a,b)==(e,p)
 assert project(20,40,1,1)==(30,30)
 assert project(160,-140,1,1)==(150,-150)
 assert project(30,-50,3,1)==(35,-35)
 assert project(180,0,1,1)==(90,0)
 assert project(0,180,1,1)==(90,180)
 for x in (-.8,-.4,.4,.8):
  for y in (-.5,-.2,.2,.5):
   z=math.sqrt(1-x*x-y*y)
   e=math.degrees(math.acos(x));p=abs(math.degrees(math.atan2(y,x)))
   assert feasible(e,p)
def main():
 selftest()
 meta=json.loads((f.ROOT/'freeze.json').read_text())
 assert meta['modelSHA256']==f.sha(f.ROOT/'models.joblib') and meta['trainingSubjects']==sorted(f.DEV)
 assert meta['codeSHA256']==f.sha(Path(__file__).with_name('frozen-sequence-validation.py'))
 assert meta['featureBaseSHA256']==f.sha(Path(__file__).with_name('sequence-context-benchmark.py'))
 locked=joblib.load(f.ROOT/'models.joblib')
 dev={};old={};old_refs={}
 for p in sorted(Path('temporal-artifacts').glob('RTMW3D-temporal-*/temporal-predictions.json')):
  rr,sub=f.read_rows(p);assert sub in f.SEEN and sub not in dev and sub not in old
  assert (p.with_name('model-sha256.txt')).read_text()==(f.ROOT/'model-sha256.txt').read_text()
  if sub in f.DEV:
   assert meta['dataHashes'][sub]['prediction']==f.sha(p)
   assert meta['dataHashes'][sub]['reference']==f.sha(p.with_name('temporal-reference.json'))
   dev[sub]=f.attach(rr,p.with_name('temporal-reference.json'))
  else:
   old[sub]=rr;old_refs[sub]=p.with_name('temporal-reference.json')
 assert set(dev)==f.DEV and set(old)==s.TEST
 dev_rows=[r for sub in sorted(dev) for r in dev[sub]];old_rows=[r for sub in sorted(old) for r in old[sub]]
 predictions=f.baselines(old_rows);predictions.update({n:{} for n in (*METHODS,'selected')})
 choices={};weights={};cv={};oof_selected={}
 for k in m.KEYS:
  candidate=meta['choices'][k]
  ex=f.examples(dev_rows,k,candidate);test=f.examples(old_rows,k,candidate)
  folds={n:{} for n in METHODS};out_of_fold={n:{} for n in METHODS}
  for sub in sorted(dev):
   tr=[q for q in ex if q[0]['subject']!=sub];va=[q for q in ex if q[0]['subject']==sub]
   h=f.predict(va,k,f.fit(tr,k,candidate));t=predict_extra(va,k,fit_extra(tr,k))
   for n,pred in zip(METHODS,(h,t,blend(h,t,k))):
    folds[n][sub]=m.metrics(dev[sub],pred,k)
    f.merge(out_of_fold[n],pred)
  costs={n:statistics.mean(q['mae']+.15*q['p90']+20*(1-q['coverage']) for q in vv.values()) for n,vv in folds.items()}
  chosen=min(METHODS,key=lambda n:costs[n])
  choices[k]=chosen;cv[k]={'cost':costs,'folds':folds}
  weights[k]=1/max(2.,statistics.mean(q['mae'] for q in folds[chosen].values()))**2
  f.merge(oof_selected,out_of_fold[chosen])
  h=f.predict(test,k,locked[k]);t=predict_extra(test,k,fit_extra(ex,k))
  alternatives=dict(zip(METHODS,(h,t,blend(h,t,k))))
  for n,pred in alternatives.items():f.merge(predictions[n],pred)
  f.merge(predictions['selected'],alternatives[chosen])
  print('ENSEMBLE_SELECT',k,chosen,json.dumps(costs),flush=True)
 projected_dev,dev_changes=project_all(oof_selected,weights)
 projected_test,test_changes=project_all(predictions['selected'],weights)
 predictions['selected_physical']=projected_test
 # Diagnostic labels are opened only after all model choices and predictions.
 old_labeled=[r for sub in sorted(old) for r in f.attach(old[sub],old_refs[sub])]
 methods=f.summarize(old_labeled,predictions)
 for n,v in methods.items():
  q=v['overall']
  print('ENSEMBLE_POOLED',n,'macro_MAE',round(statistics.mean(x['mae'] for x in q.values()),3),'macro_coverage',round(statistics.mean(x['coverage'] for x in q.values()),4),'gates',sum(x['finalPass'] for x in q.values()),flush=True)
 report={'scope':'Development-only alternative; fresh cohort remains untouched; selection folds not independent upstream','trainingSubjects':sorted(dev),'diagnosticSubjects':sorted(old),'lockedModelSHA256':meta['modelSHA256'],'choices':choices,'weights':weights,'cv':cv,'developmentProjection':{'before':{k:m.metrics(dev_rows,oof_selected,k) for k in m.KEYS},'after':{k:m.metrics(dev_rows,projected_dev,k) for k in m.KEYS},'changed':dev_changes},'diagnosticProjectionChanges':test_changes,'methods':methods}
 f.dump('angle-consistency-report.json',report)
if __name__=='__main__':main()

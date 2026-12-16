"""Fit and score experimental residual models. Entire groups excluded from
each fit; all four subjects have been used in earlier development/selection.
No prediction from this script is approved for production scoring.
"""
from pathlib import Path
import json,math,statistics
from collections import Counter
import numpy as np

ROOT=Path('benchmark-work')
SOURCES=('rtmw3d_posecrop_pinhole','full_base','heavy_base','rtmw3d_posecrop_prior','rtmw3d_posecrop_ik','full_planar','heavy_planar')
KEYS=('leftElbow','rightElbow','leftKnee','rightKnee','leftUpper','rightUpper','leftElevation','rightElevation','trunkPitch','trunkSide')
UNSIGNED=('Elbow','Knee','Elevation')
MODES=('affine','multimodel')
DEVELOPMENT={'1012','1118','1508','1602'}
def wrap(x):return (x+180)%360-180
def finite(x):return isinstance(x,(int,float)) and math.isfinite(x)
def read_angle(row,name,key):
 a=row['candidates'].get(name,{}).get(key)
 return float(a) if finite(a) else None
def features(row,key,mode):
 vals=[read_angle(row,n,key) for n in SOURCES]
 # No measurement is manufactured if all three actual 3D backends are missing.
 anchor=next((v for v in vals[:3] if v is not None),None)
 if anchor is None:return None
 x=anchor/90.
 f=[1.,x]
 if mode=='multimodel':
  f.extend([x*abs(x),math.sin(math.radians(anchor)),math.cos(math.radians(anchor))])
  for v in vals:
   f.extend([wrap(v-anchor)/90 if v is not None else 0.,1. if v is not None else 0.])
 return anchor,np.array(f,dtype=np.float64)
def fit(rows,key,mode):
 examples=[]
 for r in rows:
  f=features(r,key,mode);y=r['expected'].get(key)
  if f is None or not finite(y):continue
  a,x=f
  examples.append((r,x,wrap(y-a)))
 if len(examples)<24 or len({r['subject'] for r,_,_ in examples})<2:return None
 # Each subject/task/camera trial contributes equal aggregate weight.
 count=Counter((r['subject'],r['task'],r['camera']) for r,_,_ in examples)
 w=np.array([1/count[(r['subject'],r['task'],r['camera'])] for r,_,_ in examples])
 w*=len(w)/w.sum()
 X=np.array([x for _,x,_ in examples]);y=np.array([y for _,_,y in examples])
 reg=np.eye(X.shape[1])*len(y)*.025;reg[0,0]=len(y)*.0025
 # Fixed Huber robust ridge, no hyperparameter tuning on held-out rows.
 for _ in range(8):
  if _==0:weights=w
  else:
   e=np.abs(y-X@coef);weights=w*np.minimum(1,15/np.maximum(e,1e-9))
  coef=np.linalg.solve(X.T@(weights[:,None]*X)+reg,X.T@(weights*y))
 if not np.isfinite(coef).all():raise ValueError('Non-finite coefficients')
 return coef
def predict(row,key,mode,coef):
 f=features(row,key,mode)
 if f is None or coef is None:return None
 a,x=f
 # A bounded residual, not a claim that errors outside 60 degrees are impossible.
 delta=float(np.clip(x@coef,-60,60))
 y=a+delta
 return max(0,min(180,y)) if key.endswith(UNSIGNED) else wrap(y)
def band(k,a):
 if k.endswith('Elbow'):return int(not 60<=a<=100)
 if k.endswith('Knee'):return 0 if a<30 else 1 if a<=60 else 2
 if k.endswith('Upper'):return 1 if -20<=a<=20 else 2 if a< -20 or a<=45 else 3 if a<=90 else 4
 if k=='trunkPitch':return 1 if a==0 else 2 if abs(a)<=20 else 3 if a<0 or a<=60 else 4
 if k=='trunkSide':return int(abs(a)>10)
 return None
def metrics(rows,preds,key):
 ref=[r for r in rows if key in r['expected']]
 pairs=[(preds.get(r['id'],{}).get(key),r['expected'][key]) for r in ref]
 pairs=[(a,b) for a,b in pairs if finite(a)]
 n=len(pairs);N=len(ref);es=[wrap(a-b) for a,b in pairs];ae=sorted(map(abs,es))
 bands=[(band(key,a),band(key,b)) for a,b in pairs if band(key,a) is not None]
 m=dict(reference=N,available=n,coverage=n/N if N else None,mae=statistics.mean(ae) if n else None,p90=ae[math.ceil(.9*n)-1] if n else None,bias=statistics.mean(es) if n else None,bandAgreement=sum(a==b for a,b in bands)/len(bands) if bands else None)
 m['finalPass']=bool(n and m['coverage']>=.95 and m['mae']<=5 and m['p90']<=10 and (m['bandAgreement'] is None or m['bandAgreement']>=.85))
 return m
def baseline(rows,kind):
 out={}
 for r in rows:
  out[r['id']]={}
  for k in KEYS:
   a=read_angle(r,kind,k) if kind!='anchor' else (features(r,k,'affine') or (None,None))[0]
   if a is not None:out[r['id']][k]=a
 return out
def crossfit(rows,group,mode):
 values=sorted({r[group] for r in rows})
 out={};folds=[]
 for value in values:
  train=[r for r in rows if r[group]!=value];test=[r for r in rows if r[group]==value]
  assert not set(r['id'] for r in train)&set(r['id'] for r in test)
  assert all(r[group]!=value for r in train)
  coefs={k:fit(train,k,mode) for k in KEYS}
  for r in test:
   q={}
   for k in KEYS:
    p=predict(r,k,mode,coefs[k])
    if p is not None:q[k]=p
   out[r['id']]=q
  folds.append({'excluded':value,'trainRows':len(train),'testRows':len(test),'trainSubjects':sorted({r['subject'] for r in train}),'metrics':{k:metrics(test,out,k) for k in KEYS}})
 assert len(out)==len(rows)
 return out,folds
def main():
 d=json.loads((ROOT/'holdout-results.json').read_text())
 assert d['split']=='development-expanded' and set(d['subjects'])==DEVELOPMENT
 rows=d['rows'];assert len({r['id'] for r in rows})==len(rows)
 report={'scope':'Grouped development cross-validation, NOT an untouched final validation. All four subjects were previously evaluated. Separate subject/task/camera folds are not independent of one another.','subjects':d['subjects'],'sampleCount':len(rows),'baselines':{},'experiments':{}}
 for name in ('anchor','full_base','heavy_base','rtmw3d_posecrop_pinhole','fusion_prior_mean'):
  pred=baseline(rows,name);report['baselines'][name]={k:metrics(rows,pred,k) for k in KEYS}
 anchor=baseline(rows,'anchor')
 # All denominators include missing estimates. Paired error compares exactly
 # the same reference opportunities; fold reports show heterogeneity.
 for mode in MODES:
  for group in ('subject','task','camera'):
   out,folds=crossfit(rows,group,mode);overall={k:metrics(rows,out,k) for k in KEYS};paired={}
   for k in KEYS:
    common=[r for r in rows if k in r['expected'] and k in out[r['id']] and k in anchor[r['id']]]
    paired[k]={'n':len(common),'anchorMAE':statistics.mean(abs(wrap(anchor[r['id']][k]-r['expected'][k])) for r in common) if common else None,'learnedMAE':statistics.mean(abs(wrap(out[r['id']][k]-r['expected'][k])) for r in common) if common else None}
   label=mode+'_leave_'+group+'_out'
   report['experiments'][label]={'overall':overall,'folds':folds,'pairedVsAnchor':paired,'finalPassCount':sum(m['finalPass'] for m in overall.values())}
   print('LEARNED',label,json.dumps({k:[round(m['mae'],2) if m['mae'] is not None else None,round(m['coverage'],3) if m['coverage'] is not None else None,round(m['p90'],2) if m['p90'] is not None else None] for k,m in overall.items()}),flush=True)
 # Export both fitted candidates for reproducible browser parity checks.
 # This is deliberately NOT a selected or release-approved model.
 models={}
 parity=[]
 for mode in MODES:
  coeffs={k:fit(rows,k,mode) for k in KEYS}
  models[mode]={k:c.tolist() for k,c in coeffs.items() if c is not None}
  for r in rows[:12]:
   for k in KEYS:
    p=predict(r,k,mode,coeffs[k])
    if p is not None:
     parity.append({'mode':mode,'key':k,'candidates':r['candidates'],'expected':p})
 bundle={'schema':1,'status':'experimental-development-only','subjects':sorted(DEVELOPMENT),'sources':list(SOURCES),'models':models}
 (ROOT/'learned-models.json').write_text(json.dumps(bundle,indent=2,allow_nan=False))
 (ROOT/'learned-parity.json').write_text(json.dumps(parity,allow_nan=False))
 (ROOT/'learned-report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
 print('LEARNING COMPLETE',len(rows),'rows; frozen experimental models exported; no production activation',flush=True)
if __name__=='__main__':main()

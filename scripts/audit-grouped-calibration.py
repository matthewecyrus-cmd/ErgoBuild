"""Reproduce grouped calibration audit on the original COMFI result artifact.
Usage: python scripts/holdout-calibration-audit.py path/to/results.json
No fitted coefficients from this audit are exported to production.
"""
import json,sys
import numpy as np
rows=json.load(open(sys.argv[1]))['rows']
for group in ('subject','task'):
 print('HOLDOUT BY',group)
 for angle in ('Elbow','Upper'):
  errors={n:[] for n in ['raw','affine','zero-anchored','frozen-in-sample']}
  for g in sorted({r[group] for r in rows}):
   def samples(test):
    return np.array([(r['actual'][s+angle],r['expected'][s+angle]) for r in rows if (r[group]==g)==test for s in ['left','right'] if s+angle in r['actual'] and s+angle in r['expected']])
   train=samples(False);test=samples(True);x,y=test.T
   a,b=np.polyfit(train[:,0],train[:,1],1)
   slope=np.dot(train[:,0],train[:,1])/np.dot(train[:,0],train[:,0])
   bounds=(0,180) if angle=='Elbow' else (-180,180)
   pred={'raw':x,'affine':np.clip(a*x+b,*bounds),'zero-anchored':np.clip(slope*x,*bounds),'frozen-in-sample':.89*x+32.6 if angle=='Elbow' else np.sign(x)*np.maximum(0,.964*abs(x)-18.7)}
   scores={k:round(float(np.mean(abs(v-y))),2) for k,v in pred.items()}
   print(angle,g,'n',len(x),'coefficients',round(a,4),round(b,4),scores)
   for k,v in pred.items():errors[k].extend(abs(v-y))
  print('POOLED',angle,{k:{'MAE':round(float(np.mean(v)),2),'P90':round(float(np.quantile(v,.9)),2)} for k,v in errors.items()})

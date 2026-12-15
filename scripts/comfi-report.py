import json, math, statistics, collections
from pathlib import Path
data=json.loads(Path('benchmark-work/results.json').read_text());rows=data['rows']
def diff(a,b):return (a-b+180)%360-180
def band(k,a):
 if k.endswith('Elbow'):return int(not 60<=a<=100)
 if k.endswith('Knee'):return 0 if a<30 else 1 if a<=60 else 2
 if k.endswith('Upper'):return 1 if -20<=a<=20 else 2 if a< -20 or a<=45 else 3 if a<=90 else 4
 if k=='trunkPitch':return 1 if a==0 else 2 if abs(a)<=20 else 3 if a<0 or a<=60 else 4
 if k=='trunkSide':return int(abs(a)>10)
 return None
def metrics(rs):
 result={}
 for key in sorted({k for r in rs for k in r['expected']}):
  relevant=[r for r in rs if key in r['expected']]
  matched=[r for r in relevant if key in r['actual']]
  e=[diff(r['actual'][key],r['expected'][key]) for r in matched]
  abs_e=sorted(map(abs,e));n=len(e);N=len(relevant)
  fit=[r for r in matched if key in r['fit']]
  b=[(band(key,r['actual'][key]),band(key,r['expected'][key])) for r in matched]
  b=[(a,c) for a,c in b if a is not None]
  m=dict(n=N,measured=n,coverage=round(n/N,4),mae=round(statistics.mean(abs_e),3) if n else None,rmse=round(math.sqrt(statistics.mean(x*x for x in e)),3) if n else None,bias=round(statistics.mean(e),3) if n else None,p90=round(abs_e[math.ceil(.9*n)-1],3) if n else None,within10=round(sum(x<=10 for x in abs_e)/n,4) if n else None,bandAgreement=round(sum(a==c for a,c in b)/len(b),4) if b else None,bandUnder=round(sum(a<c for a,c in b)/len(b),4) if b else None,fitPairs=len(fit),rawMAEOnFit=round(statistics.mean(abs(diff(r['actual'][key],r['expected'][key])) for r in fit),3) if fit else None,fitMAE=round(statistics.mean(abs(diff(r['fit'][key],r['expected'][key])) for r in fit),3) if fit else None)
  m['passesPilotTarget']=m['coverage']>=.95 and n>0 and m['mae']<=7 and m['p90']<=15 and (m['bandAgreement'] is None or m['bandAgreement']>=.85)
  result[key]=m
 return result
report=dict(dataset=data['dataset'],subjects=data['subjects'],trials=data['trials'],sampleCount=len(rows),accepted=sum(r['accepted'] for r in rows),overall=metrics(rows),byTask={k:metrics([r for r in rows if r['task']==k]) for k in sorted({r['task'] for r in rows})},byCamera={str(k):metrics([r for r in rows if r['camera']==k]) for k in sorted({r['camera'] for r in rows})},bySubject={k:metrics([r for r in rows if r['subject']==k]) for k in data['subjects']},targets={'MAE_deg':7,'P90_deg':15,'coverage':.95,'postureBandAgreement':.85},scope='Exploratory subset, not independent product certification. Matched joint-center-derived reference conventions; no head or wrist or final worksheet score validation. Camera level assumption retained. Samples within subject correlated.')
Path('benchmark-work/report.json').write_text(json.dumps(report,indent=2))
print('SAMPLES',report['sampleCount'],'ACCEPTED',report['accepted'])
print('OVERALL',json.dumps(report['overall']))
for task,v in report['byTask'].items():print('TASK',task,json.dumps({k:{'mae':x['mae'],'coverage':x['coverage']} for k,x in v.items()}))
print('PASS_COUNT',sum(v['passesPilotTarget'] for v in report['overall'].values()),'OF',len(report['overall']))

"""Native-rate retrospective comparison against COMFI anatomical DOF magnitude.
Archived 33-point BlazePose Heavy. No model inference/new videos or fit. Unknown
axial pronation and true bilateral shoulder shrug remain unscored.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
from measurement_head_hand import measure,visible_mask,FIELDS
ARTIFACTS={('Crouching',0):17799950529,('Crouching',2):17798963414,('SideOverhead',0):17799776022,('SideOverhead',2):17800475457}
def metrics(r,p,mask):
    r=np.asarray(r);p=np.asarray(p);ok=np.isfinite(r)&np.isfinite(p)&mask
    a,b=abs(r[ok]),abs(p[ok]);e=np.sort(abs(b-a))
    return {'reference_count':int(np.isfinite(r).sum()),'scored':int(ok.sum()),'coverage_pct':float(100*ok.sum()/np.isfinite(r).sum()),'mae_deg':float(e.mean()) if len(e) else None,'p90_deg':float(e[math.ceil(.9*len(e))-1]) if len(e) else None,'pearson_magnitude_r':float(np.corrcoef(a,b)[0,1]) if len(e)>1 and a.std()>0 and b.std()>0 else None}
def main():
    ap=argparse.ArgumentParser()
    for a in ('artifacts','reference','out'):ap.add_argument('--'+a,type=Path,required=True)
    args=ap.parse_args();manifest=json.loads((args.reference/'manifest.json').read_text())
    records=[]
    for (task,cam),aid in ARTIFACTS.items():
        f=args.artifacts/str(aid)/f'4827-{task}-{cam}-heavy.npz';z=np.load(f)
        gate=json.loads((f.parent/f'4827-{task}-{cam}-gate.json').read_text())
        assert gate['weightsSha256']=='64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b' and gate['delegate']=='CPU'
        data=(args.reference/(task+'.csv')).read_bytes();m=manifest[task]
        assert hashlib.sha256(data).hexdigest()==m['sha256']
        dof=list(csv.DictReader(data.decode('utf-8-sig').splitlines()))
        assert len(dof)==m['count']==int(z['count'])==len(z['world']) and np.array_equal(z['frames'],np.arange(len(dof))) and int(z['sourceFPS'])==40
        refs={k:np.array([math.degrees(float(r[v+'[rad]'])) for r in dof]) for k,v in FIELDS.items()}
        pred=measure(z['world']);masks={k:visible_mask(z['confidence'],k,.65) for k in FIELDS}
        records.append((task,cam,refs,pred,masks))
    def group(rows):
        out={}
        for k in FIELDS:
            ref=np.concatenate([r[2][k] for r in rows]);pred=np.concatenate([r[3][k] for r in rows]);mask=np.concatenate([r[4][k] for r in rows])
            out[k]={'all_finite':metrics(ref,pred,np.ones(len(ref),dtype=bool)),'confidence_065':metrics(ref,pred,mask)}
        return out
    report={'scope':'Retrospective native-rate 40Hz subject 4827, 4 recordings, absolute geometric proxy vs absolute COMFI anatomical DOF (not identical definitions). Fixed projection, no sign fitting or thresholds fitted. Two camera views processed independently. No release claim.','reference_artifact':17864812570,'track_artifacts':{f'{t}-{c}':a for (t,c),a in ARTIFACTS.items()},'frames':sum(len(r[2]['neckPitch']) for r in records),
        'all':group(records),'by_task':{t:group([r for r in records if r[0]==t]) for t in ('Crouching','SideOverhead')},
        'by_recording':{f'{r[0]}-{r[1]}':group([r]) for r in records},'unmeasured':['forearm pronation/supination','true bilateral clavicle elevation']}
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for k,v in report['all'].items():
        a,b=v.values();print(k,'MAE',round(a['mae_deg'],2),'P90',round(a['p90_deg'],2),'r',round(a['pearson_magnitude_r'],2),'confidence coverage',round(b['coverage_pct'],1),'gated MAE',round(b['mae_deg'],2) if b['mae_deg'] is not None else None)
if __name__=='__main__':main()

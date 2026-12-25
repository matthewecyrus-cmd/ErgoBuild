"""Evaluate v4-inspired fixed temporal denoising and bone rescaling on real
archived observations, no model inference, refitting, or cross-camera fusion.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
from measurement_temporal_refiner import refine,flexion,parent_first_projection
from measurement_head_hand import measure,FIELDS as HEAD_FIELDS
from measurement_release_gate import category,audit,STREAM
IDS={('Crouching',0):17799950529,('Crouching',2):17798963414,('SideOverhead',0):17799776022,('SideOverhead',2):17800475457}
CHAINS={'leftElbow':(11,13,15),'rightElbow':(12,14,16),'leftKnee':(23,25,27),'rightKnee':(24,26,28)}
FIELDS={k:f'{k[:4].capitalize() if k.startswith("left") else "Right"}_{"Elbow" if "Elbow" in k else "Knee"}_Flexion_Extension' for k in CHAINS}
def reference(root,key,count):
    m=json.loads((root/'manifest.json').read_text())[key];b=(root/(key+'.csv')).read_bytes()
    assert hashlib.sha256(b).hexdigest()==m['sha256']
    data=list(csv.DictReader(b.decode('utf-8-sig').splitlines()));assert len(data)==count
    return data
def metrics(ref,p):
    a,b=np.abs(ref),np.abs(p);ok=np.isfinite(a)&np.isfinite(b);e=np.sort(abs(a[ok]-b[ok]))
    return {'coverage_pct':float(100*ok.sum()/np.isfinite(a).sum()),'scored':int(ok.sum()),'mae':float(e.mean()) if len(e) else None,'p90':float(e[math.ceil(.9*len(e))-1]) if len(e) else None}
def main():
    ap=argparse.ArgumentParser()
    for a in ('artifacts','reference','out'):ap.add_argument('--'+a,type=Path,required=True)
    args=ap.parse_args();records=[]
    for (task,cam),aid in IDS.items():
        p=args.artifacts/str(aid)/f'4827-{task}-{cam}-heavy.npz';z=np.load(p);frames=z['frames'];n=int(z['count'])
        assert np.array_equal(frames,np.arange(n)) and int(z['sourceFPS'])==40
        data=reference(args.reference,task,n)
        ref={k:np.array([math.degrees(float(r[v+'[rad]'])) for r in data]) for k,v in {**FIELDS,**HEAD_FIELDS}.items()}
        pose=z['world'];proj=parent_first_projection(pose,z['confidence'],CHAINS.values())
        raw={**{k:flexion(pose,v) for k,v in CHAINS.items()},**measure(pose)}
        length={k:flexion(proj,v) for k,v in CHAINS.items()}
        den={k:refine(v,frames,circular=k in HEAD_FIELDS) for k,v in raw.items()}
        for k in CHAINS:den[k]=np.clip(den[k],0,180)
        both={k:np.clip(refine(v,frames),0,180) for k,v in length.items()}
        for k in raw:
            assert np.array_equal(np.isfinite(raw[k]),np.isfinite(den[k]))
        records.append((task,cam,ref,{'raw':raw,'temporal':den,'bone_projection':length,'projection_temporal':both}))
    def group(rows):
        output={}
        for k in {**FIELDS,**HEAD_FIELDS}:
            ref=np.concatenate([x[2][k] for x in rows])
            output[k]={m:metrics(ref,np.concatenate([x[3][m][k] for x in rows])) for m in rows[0][3] if k in rows[0][3][m]}
        return output
    # Frozen 10 Hz full-body stream: explicit native stride 4; do not cross recordings.
    root=args.artifacts/'dof';manifest=json.loads((root/'manifest.json').read_text())
    p=json.loads((args.artifacts/'17234629522'/'locked-predictions.json').read_text())
    audit_rows=[];expected=set()
    for key,m in manifest.items():
        n=m['native_video_count'];data=reference(root,key,n);frames=np.arange(0,n,4)
        for c in (0,2):
            fids=[f'{key}-{c}-{f}' for f in frames];expected.update(fids)
            for k,v in FIELDS.items():
                backbone='blend' if 'Elbow' in k else 'expanded'
                x=np.array([p[backbone][fid].get(k) for fid in fids],dtype=float)
                y=np.clip(refine(x,frames,step=4),0,180)
                assert np.array_equal(np.isfinite(x),np.isfinite(y))
                for fid,f,a,b in zip(fids,frames,x,y):
                    a=float(a) if np.isfinite(a) else None;b=float(b) if np.isfinite(b) else None
                    audit_rows.append({'id':fid,'joint':k,'reference_stream':STREAM,'reference_deg':abs(math.degrees(float(data[f][v+'[rad]']))),'baseline_deg':a,'candidate_deg':b,'baseline_category':category(k,a),'candidate_category':category(k,b)})
    assert len(expected)==10072 and set(p['blend'])==set(p['expanded'])==expected
    out={'scope':'Retrospective native 40Hz Heavy and independent camera 10Hz frozen prediction diagnostics. Fixed seven samples, no learned parameters or tuned windows. Smoothing is offline zero-phase, not causal; 7 samples at 10Hz spans a longer time than at 40Hz. Anatomical magnitude is not equivalent to geometric proxy. Parent-first rescaling is not IK or recovered depth.','native_all':group(records),'native_by_task':{t:group([x for x in records if x[0]==t]) for t in ('Crouching','SideOverhead')},'native_by_recording':{f'{x[0]}-{x[1]}':group([x]) for x in records},'frozen_gate':audit(audit_rows,expected)}
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for k,v in out['native_all'].items():print(k,{m:round(s['mae'],3) for m,s in v.items()})
    for k,v in out['frozen_gate']['joints'].items():
        b,c=v['all']['baseline'],v['all']['candidate'];print('frozen',k,round(b['mae_deg'],3),round(c['mae_deg'],3),round(b['exact_pct_all'],2),round(c['exact_pct_all'],2),v['all']['failures'])
if __name__=='__main__':main()

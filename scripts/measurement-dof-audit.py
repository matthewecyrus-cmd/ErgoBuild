"""Compare recorded anatomical DOFs to the existing geometry replay.
Diagnostic only: model DOFs and geometric segment angles need not be equivalent.
No thresholds fitted; no video or model inference. Never mix camera views.
"""
import argparse,csv,hashlib,json,math,subprocess
from pathlib import Path
import numpy as np
from importlib.machinery import SourceFileLoader
replay=SourceFileLoader('replay',str(Path(__file__).with_name('measurement-replay.py'))).load_module()
def stats(r,p):
    r=np.array(r,dtype=float);p=np.array(p,dtype=float)
    good=np.isfinite(r)&np.isfinite(p); a=r[good];b=p[good]
    e=np.sort(np.abs(b-a))
    if not len(e):return {'reference_count':int(np.isfinite(r).sum()),'scored':0}
    return {'reference_count':int(np.isfinite(r).sum()),'scored':len(e),
            'mae':float(e.mean()),'p90':float(e[math.ceil(.9*len(e))-1]),
            'signed_bias':float((b-a).mean()),
            'pearson_r':float(np.corrcoef(a,b)[0,1]) if len(e)>1 and a.std()>0 and b.std()>0 else None}
def main():
    ap=argparse.ArgumentParser()
    for arg in ('tracks','geometry','dof','out'):ap.add_argument('--'+arg,type=Path,required=True)
    a=ap.parse_args()
    manifest=json.loads((a.dof/'manifest.json').read_text()); rows=[]; targets={}; skipped={}
    fields={'trunkRotation':'Thoracic_Internal_External_Rotation','leftElbow':'Left_Elbow_Flexion_Extension','rightElbow':'Right_Elbow_Flexion_Extension','leftKnee':'Left_Knee_Flexion_Extension','rightKnee':'Right_Knee_Flexion_Extension'}
    ranges={}
    for s in replay.SUBJECTS:
        for t in replay.TASKS:
            key=f'{s}-{t}';m=manifest[key]
            data=(a.dof/(key+'.csv')).read_bytes();assert hashlib.sha256(data).hexdigest()==m['sha256']
            dof=list(csv.DictReader(data.decode('utf-8-sig').splitlines()))
            assert len(dof)==m['aligned_angle_rows']
            if not m['row_count_matches']:
                skipped[key]={'native':m['native_video_count'],'aligned':len(dof)};continue
            gp=np.load(a.geometry/(key+'.npz'))['points']
            for c in (0,2):
                z=np.load(a.tracks/f'{key}-{c}.npz');frames=z['frames'];tracks=z['tracks']
                assert int(z['count'])==len(dof)==m['native_video_count']
                assert len(gp)==len(frames)==len(tracks) and np.array_equal(frames,np.arange(len(frames))*4)
                for i,f in enumerate(frames):
                    fid=f'{key}-{c}-{int(f)}'; targets[fid]={k:abs(math.degrees(float(dof[int(f)][v+'[rad]']))) for k,v in fields.items()}
                    rows.append(dict(id=fid,reference=replay.safe(gp[i]),landmarks=replay.safe(tracks[i,0,:,3:7])))
                    if c==0:
                        for field in m['angle_fields']:
                            ranges.setdefault(field,[]).append(math.degrees(float(dof[int(f)][field])))
    assert rows,'No count-compatible recordings; inspect alignment rather than guessing offsets'
    result=subprocess.run(['node',str(Path(__file__).with_name('measurement-replay.mjs'))],
        input='\n'.join(json.dumps(x,allow_nan=False) for x in rows)+'\n',text=True,capture_output=True,check=True)
    out=[json.loads(x) for x in result.stdout.splitlines()];assert [r['id'] for r in out]==[r['id'] for r in rows]
    def group(subset):
        return {k:{m:stats([targets[r['id']][k] for r in subset],[r[m].get(k) for r in subset]) for m in ('reference','legacy','candidate')} for k in fields}
    report={'scope':'Magnitude correspondence diagnostic, not anatomical equivalence or risk-score validation. Row ordinal joined to native frame after exact aligned row count and cached stride checks; published aligned CSV has no frame ID. Reference means geometric joint-center angle. No sign or convention fitting.',
        'frames':len(out),'recordings':len(set(x['id'].rsplit('-',1)[0] for x in out)),'skipped':skipped,'all':group(out),
        'by_task':{t:group([r for r in out if r['id'].split('-')[1]==t]) for t in replay.TASKS},
        'by_camera':{str(c):group([r for r in out if r['id'].split('-')[2]==str(c)]) for c in (0,2)},
        'reference_ranges_degrees':{k:{'count':int(np.isfinite(v).sum()),'min':float(np.nanmin(v)),'max':float(np.nanmax(v)),'p05':float(np.nanpercentile(v,5)),'p95':float(np.nanpercentile(v,95))} for k,v in ranges.items() if np.isfinite(v).any()}}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'frames':report['frames'],'skipped':skipped,'all':report['all']},indent=2))
if __name__=='__main__': main()

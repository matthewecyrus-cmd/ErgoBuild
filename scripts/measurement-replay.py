"""Replays app-native geometry on original MediaPipe Full world tracks.
No new pose inference, training, or cross-camera fusion.
Requires Node >=22.18 and numpy. Uses extracted Actions artifacts.
"""
import argparse,json,math,subprocess
from pathlib import Path
import numpy as np
SUBJECTS=('4509','4612','4665','4687')
TASKS=('Crouching','Lifting','SideOverhead')
ARTIFACTS=(17233121497,17233517117,17235696055,17232347221)
KEYS=('leftElbow','rightElbow','leftKnee','rightKnee','leftElevation','rightElevation','trunkInclination','trunkRotation')
def safe(v): return np.where(np.isfinite(v),v,None).tolist()
def metrics(rows,key,model):
    r=np.array([np.nan if (v:=a['reference'][key]) is None else v for a in rows])
    p=np.array([np.nan if (v:=a[model].get(key)) is None else v for a in rows])
    good=np.isfinite(r)&np.isfinite(p)
    err=np.sort(abs(p[good]-r[good]))
    return dict(reference=int(np.isfinite(r).sum()),scored=int(good.sum()),
                mae=round(float(err.mean()),4) if len(err) else None,
                p90=round(float(err[math.ceil(.9*len(err))-1]),4) if len(err) else None)
def twist_proxy(rows,model):
    # 20 degrees reproduces the legacy engine's heuristic; not a clinical cutoff.
    r=np.array([np.nan if (v:=a['reference']['trunkRotation']) is None else v for a in rows])
    p=np.array([np.nan if (v:=a[model]['trunkRotation']) is None else v for a in rows])
    valid=np.isfinite(r)&np.isfinite(p); high=np.isfinite(r)&(r>20); low=np.isfinite(r)&(r<=20)
    def rate(n,d): return round(100*n/d,2) if d else None
    return dict(reference_high=int(high.sum()),reference_low=int(low.sum()),
        scored=int(valid.sum()),missed_high_including_missing=int((high&(~valid|(p<=20))).sum()),
        false_high=int((low&valid&(p>20)).sum()),
        agreement_pct=rate((valid&((r>20)==(p>20))).sum(),valid.sum()),
        high_recall_pct=rate((high&valid&(p>20)).sum(),high.sum()),
        false_high_pct=rate((low&valid&(p>20)).sum(),(low&valid).sum()))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tracks',type=Path,required=True)
    ap.add_argument('--geometry',type=Path,required=True)
    ap.add_argument('--reference-parent',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    refs={}
    for a in ARTIFACTS:
        more=json.loads((args.reference_parent/str(a)/'temporal-reference.json').read_text())
        assert not refs.keys()&more.keys();refs.update(more)
    rows=[]
    for s in SUBJECTS:
        for t in TASKS:
            gp=np.load(args.geometry/f'{s}-{t}.npz')['points']
            for c in (0,2):
                z=np.load(args.tracks/f'{s}-{t}-{c}.npz')
                frames=z['frames'];tracks=z['tracks']
                assert len(gp)==len(frames)==len(tracks) and np.array_equal(frames,np.arange(len(frames))*4)
                assert int(z['count'])>int(frames[-1]) and int(z['count'])<=int(frames[-1])+4
                for i,f in enumerate(frames):
                    fid=f'{s}-{t}-{c}-{int(f)}';assert fid in refs
                    rows.append(dict(id=fid,reference=safe(gp[i]),landmarks=safe(tracks[i,0,:,3:7])))
    assert len(rows)==len(refs)==10072 and len({r['id'] for r in rows})==len(rows)
    result=subprocess.run(['node',str(Path(__file__).with_name('measurement-replay.mjs'))],
        input='\n'.join(json.dumps(r,allow_nan=False) for r in rows)+'\n',text=True,capture_output=True,check=True)
    out=[json.loads(s) for s in result.stdout.splitlines()]
    assert [r['id'] for r in out]==[r['id'] for r in rows]
    errors=[]
    for row in out:
        for k in ('leftElbow','rightElbow','leftKnee','rightKnee','leftElevation','rightElevation','trunkPitch','trunkSide','leftUpper','rightUpper'):
            v=row['reference'].get(k);w=refs[row['id']].get(k)
            if v is None or w is None: assert v is None and w is None,(row['id'],k,v,w)
            else: errors.append(abs(v-w))
    assert max(errors)<1e-6,max(errors)
    def group(subset):
        return {key:{m:metrics(subset,key,m) for m in ('legacy','candidate')} for key in KEYS}
    report=dict(scope='Retrospective geometry-only replay, direct MediaPipe Full world tracks; no new model, no complete ergonomic scores. Camera vertical assumed for diagnostic inclination. Rotation reference is shoulder/pelvis joint-center-derived twist magnitude, not a separately validated clinical angle.',
      frames=len(out),subjects=list(SUBJECTS),recordings=24,reference_parity_max_deg=max(errors),all=group(out),
      by_camera={str(c):group([r for r in out if int(r['id'].split('-')[2])==c]) for c in (0,2)},
      by_task={t:group([r for r in out if r['id'].split('-')[1]==t]) for t in TASKS},
      twist_proxy_20deg={m:twist_proxy(out,m) for m in ('legacy','candidate')},
      unavailable=['wrist flexion/deviation/twist','neck flexion/rotation/side bend','true shoulder shrug','foot support','force/exposure'])
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report['all'],indent=2))
if __name__=='__main__':main()

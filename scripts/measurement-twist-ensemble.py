"""Retrospective fixed, unfitted single-camera mirror test.
Compare geometric twist magnitude against cached marker joint centers.
Never combines camera 0 and 2. Threshold 20 is a legacy diagnostic only.
"""
import argparse,math,json
from pathlib import Path
import numpy as np
def unit(v):
    n=np.linalg.norm(v,axis=-1,keepdims=True)
    return np.divide(v,n,out=np.full_like(v,np.nan,dtype=float),where=n>1e-8)
def twist(p):
    axis=unit((p[:,0]+p[:,1]-p[:,6]-p[:,7])/2)
    def project(v):return unit(v-np.sum(v*axis,axis=-1,keepdims=True)*axis)
    hip=project(p[:,7]-p[:,6]); shoulder=project(p[:,1]-p[:,0])
    return np.abs(np.degrees(np.arctan2(np.sum(np.cross(hip,shoulder)*axis,axis=-1),np.sum(hip*shoulder,axis=-1))))
def metrics(r,p):
    good=np.isfinite(r)&np.isfinite(p);e=np.sort(np.abs(r[good]-p[good]))
    high=np.isfinite(r)&(r>20);low=np.isfinite(r)&(r<=20)
    return dict(scored=int(good.sum()),reference_high=int(high.sum()),mae=float(e.mean()),p90=float(e[math.ceil(.9*len(e))-1]),
                elevated_recall_pct=float(100*(high&good&(p>20)).sum()/high.sum()) if high.any() else None,
                false_elevated_pct=float(100*(low&good&(p>20)).sum()/(low&good).sum()) if (low&good).any() else None)
def main():
    ap=argparse.ArgumentParser()
    for x in ('tracks','geometry','out'):ap.add_argument('--'+x,type=Path,required=True)
    a=ap.parse_args();rows=[]
    for path in sorted(a.tracks.glob('*.npz')):
        z=np.load(path);s,t,c=path.stem.split('-')
        p=z['tracks'][:,:,:12,3:6].astype(float);r=np.load(a.geometry/f'{s}-{t}.npz')['points']
        assert len(p)==len(r) and np.array_equal(z['frames'],np.arange(len(p))*4)
        d,m=twist(p[:,0]),twist(p[:,1]); ref=twist(r)
        # Require both models for fusion; no hidden ground-truth selection.
        rows.append((c,t,ref,{'direct':d,'mirror':m,'mean':(d+m)/2,'max':np.maximum(d,m)}))
    def group(rows):
        ref=np.concatenate([x[2] for x in rows])
        return {k:metrics(ref,np.concatenate([x[3][k] for x in rows])) for k in rows[0][3]}
    report={'scope':'Unfitted retrospective mirror diagnostic, geometry-magnitude reference, not an independent twist risk validation. Both variants required for fusion.',
        'frames':sum(len(x[2]) for x in rows),'all':group(rows),
        'by_camera':{c:group([x for x in rows if x[0]==c]) for c in ('0','2')},
        'by_task':{t:group([x for x in rows if x[1]==t]) for t in ('Crouching','Lifting','SideOverhead')}}
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['all'],indent=2))
if __name__=='__main__':main()

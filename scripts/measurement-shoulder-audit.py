"""Existing pose proxy versus aligned anatomical shoulder DOF magnitude.
Separate geometric/reference correspondence from pose error. No sign fitting
or clinical threshold selection; no new inference or training.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,n,out=np.full_like(x,np.nan,dtype=float),where=n>1e-8)
def metrics(r,p):
    ok=np.isfinite(r)&np.isfinite(p);r,p=r[ok],p[ok];e=np.sort(np.abs(p-r))
    return {'scored':len(e),'mae':float(e.mean()),'p90':float(e[math.ceil(.9*len(e))-1]),'r':float(np.corrcoef(r,p)[0,1]) if r.std()>0 and p.std()>0 else None}
def proxy(x):
    spine=unit((x[:,0]+x[:,1]-x[:,6]-x[:,7])/2)
    shoulders=x[:,1]-x[:,0];sa=unit(shoulders-(shoulders*spine).sum(-1,keepdims=True)*spine)
    u=unit(x[:,2]-x[:,0]);v=unit(x[:,3]-x[:,1]);out={}
    for side,arm,sign in [('left',u,-1),('right',v,1)]:
        lat=(arm*sa).sum(-1)*sign;down=-(arm*spine).sum(-1)
        out[side+'departure']=np.degrees(np.arcsin(np.clip(lat,-1,1)))
        # Alternative fixed frontal projection, ill-conditioned for sagittal arms.
        out[side+'frontal']=np.degrees(np.arctan2(lat,down))
        out[side+'shrug']=np.degrees(np.arcsin(np.clip((unit(shoulders)*spine).sum(-1)*sign,-1,1)))
    return out
def main():
    ap=argparse.ArgumentParser()
    for a in ('tracks','geometry','dof','out'):ap.add_argument('--'+a,type=Path,required=True)
    a=ap.parse_args();manifest=json.loads((a.dof/'manifest.json').read_text());rows=[]
    for f in sorted(a.tracks.glob('*.npz')):
        key=f.stem.rsplit('-',1)[0];m=manifest[key];z=np.load(f);g=np.load(a.geometry/(key+'.npz'))['points']
        data=(a.dof/(key+'.csv')).read_bytes()
        assert hashlib.sha256(data).hexdigest()==m['sha256'] and m['row_count_matches']
        d=list(csv.DictReader(data.decode('utf-8-sig').splitlines()))
        assert len(d)==int(z['count']) and len(g)==len(z['frames']) and np.array_equal(z['frames'],np.arange(0,len(d),4))
        r={}
        for s in ('left','right'):
            for v,n in [('abd','Shoulder_Abduction_Adduction'),('clav','Clavicle_Elevation_Depression')]:
                r[s+v]=np.array([math.degrees(float(d[int(i)][s.capitalize()+'_'+n+'[rad]'])) for i in z['frames']])
        rows.append((r,proxy(g),proxy(z['tracks'][:,0,:12,3:6]),proxy(z['tracks'][:,1,:12,3:6])))
    r=np.concatenate([x[0]['leftclav'] for x in rows]);s=np.concatenate([x[0]['rightclav'] for x in rows]);assert len(r)==10072
    report={'scope':'Retrospective magnitude correspondence only; anatomical model DOFs and geometric segment proxies are not equivalent. No clinical threshold, sign fitting, new inference, or scoring changes.',
        'frames':len(r),'recordings':len(rows),'both_clavicle_DOF_values_gt_positive_10deg_diagnostic':int(((r>10)&(s>10)).sum()),'measurements':{}}
    for side in ('left','right'):
        for name in ('departure','frontal','shrug'):
            ref=np.concatenate([x[0][side+('clav' if name=='shrug' else 'abd')] for x in rows])
            report['measurements'][side+name]={n:metrics(abs(ref),abs(np.concatenate([x[i][side+name] for x in rows]))) for i,n in [(1,'marker_geometry'),(2,'direct_pose'),(3,'mirrored_pose')]}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

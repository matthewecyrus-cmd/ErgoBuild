"""External research benchmark. All frames at 10 Hz. Repetition interiors reported separately."""
from pathlib import Path
import numpy as np,json,math,hashlib,runpy,statistics
here=Path(__file__).resolve().parent
metric=runpy.run_path(str(here/'holdout-rtmw3d-learn.py'))['metrics']
band=runpy.run_path(str(here/'arm-audit.py'))['band']
keys=('leftElbow','rightElbow','rightUpper')
def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.where(n>1e-8,n,np.nan)
def dot(x,y):return np.sum(x*y,axis=-1)
def reference(p):
    # Arm, ForeArm, Hand and UpLeg origins correspond to shoulder, elbow, wrist and hip.
    ls,rs,le,re,lw,rw,lh,rh,lf,rf,lt,rt=p.transpose(1,0,2)
    down=unit(lh+rh-ls-rs)
    lateral=unit(ls-rs-down*dot(ls-rs,down)[:,None])
    fw=np.cross(lateral,down)
    # Determine the source coordinate handedness from foot directions, not predictions.
    check=np.nanmedian(dot(fw,unit(lt+rt-lf-rf)))
    assert abs(check)>.2,check
    fw*=np.sign(check)
    def bend(a,b,c):return np.degrees(np.arccos(np.clip(dot(unit(b-a),unit(c-b)),-1,1)))
    arm=unit(re-rs)
    f=dot(arm,fw);d=dot(arm,down)
    pitch=np.where(np.hypot(f,d)>=.15,np.degrees(np.arctan2(f,d)),np.nan)
    return np.column_stack([bend(ls,le,lw),bend(rs,re,rw),pitch]),float(check)
def check(rows,p,k,m):
    valid=[r for r in rows if k in r['expected']]
    pairs=[(p[r['id']][k],r['expected'][k]) for r in valid if k in p[r['id']]]
    assert len(valid)==m['reference'] and len(pairs)==m['available']
    if not pairs:
        assert not m['finalPass']
        return
    errors=sorted(abs(math.remainder(u-v,360)) for u,v in pairs)
    n=len(errors);mae=statistics.mean(errors);p90=errors[math.ceil(n*.9)-1]
    agree=statistics.mean(band(k,u)==band(k,v) for u,v in pairs)
    coverage=n/len(valid)
    assert abs(mae-m['mae'])<1e-8 and abs(p90-m['p90'])<1e-8 and m['coverage']==coverage and m['bandAgreement']==agree
    assert m['finalPass']==(mae<=5 and p90<=10 and coverage>=.95 and agree>=.85)
def run():
    locks=json.loads(Path('external-lock.json').read_text())
    for file,digest in locks.items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest
    data=json.loads(Path('external-predictions.json').read_text())
    groups={'exact_length':[],'all_index_matched':[],'repetition_interiors':[]};pred={};signs=[]
    assert len(data)==9
    for trial,record in data.items():
        z=np.load('reference/'+trial+'.npz')
        n=int(z['count']);person=str(int(z['person']))
        assert n-record['count'] in (0,1) and len(z['p'])==(n+2)//3
        assert len(record['rows'])==(record['count']+2)//3
        assert person not in groups
        groups[person]=[]
        y,sign=reference(z['p']);signs.append(np.sign(sign))
        print(trial,n,round(sign,3))
        for j,(v,scores) in enumerate(zip(y,record['rows'])):
            i=f'{trial}-{3*j}'
            row=dict(id=i,expected={k:float(q) for k,q in zip(keys,v) if np.isfinite(q)})
            groups['all_index_matched'].append(row);groups[person].append(row)
            if n==record['count']:groups['exact_length'].append(row)
            if any(start<3*j<end-1 for start,end in z['intervals']):groups['repetition_interiors'].append(row)
            for method,angles in scores.items():pred.setdefault(method,{})[i]=angles
    assert len(set(signs))==1
    out={}
    for group,rows in groups.items():
        assert rows
        out[group]={}
        for method,p in pred.items():
            d={k:metric(rows,p,k) for k in keys}
            for k,m in d.items():check(rows,p,k,m)
            out[group][method]=d
            if group in ('exact_length','all_index_matched','repetition_interiors'):print(group,method,len(rows),[(round(m['mae'],2),round(m['p90'],2),round(m['coverage'],3)) for m in d.values()])
    Path('external-arm-results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':run()

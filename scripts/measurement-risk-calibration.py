"""Leave-one-subject-out calibration of *prediction decision boundaries*.
Clinical reference categories never change. Frozen upstream estimator has
historical selection exposure: this is not a fully independent release test.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
from measurement_hybrid import personalized,hybrid
from measurement_release_gate import angle,category,evaluate
from importlib.machinery import SourceFileLoader
audit=SourceFileLoader('hybrid_audit',str(Path(__file__).with_name('measurement-hybrid-audit.py'))).load_module()

def predict(x,lo,hi):
    x=np.asarray(x,dtype=float)
    return np.where(np.isfinite(x),(x<lo)|(x>hi),False)

def choose(x,ref,base,subject):
    """Pick on training subjects only; require no loss of recall, exact
    agreement or false-elevation rate on every training subject vs baseline.
    If no candidate qualifies, freeze default routing entirely.
    """
    finite=np.isfinite(x);basefinite=np.isfinite(base);truth=(ref<60)|(ref>100)
    bp=predict(base,60,100)
    def counts(pr,valid,m):
        return (int((pr&truth&m&valid).sum()),int((pr&~truth&m&valid).sum()),int(((pr==truth)&valid&m).sum()))
    masks=[subject==s for s in sorted(set(subject))]
    baseline=[counts(bp,basefinite,m) for m in masks]
    best=None
    for lo in sorted(set(range(45,76,2))|{60}):
        for hi in sorted(set(range(85,116,2))|{100}):
            if lo>=hi:continue
            pp=predict(x,lo,hi)
            cc=[counts(pp,finite,m) for m in masks]
            if any(c[0]<b[0] or c[1]>b[1] or c[2]<b[2] for c,b in zip(cc,baseline)):continue
            gains=[c[0]-b[0] for c,b in zip(cc,baseline)]
            if sum(gains)<=0:continue
            score=(sum(gains),min(gains),-sum(c[1] for c in cc),-abs(lo-60)-abs(hi-100))
            if best is None or score>best[0]:best=(score,lo,hi)
    return None if best is None else best[1:]

def main():
    ap=argparse.ArgumentParser()
    for k in ('artifacts','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();root=a.artifacts/'dof';manifest=json.loads((root/'manifest.json').read_text())
    p=json.loads((a.artifacts/'17234629522'/'locked-predictions.json').read_text());data={j:[] for j in audit.CHAINS}
    for key,m in sorted(manifest.items()):
        d=(root/(key+'.csv')).read_bytes();assert hashlib.sha256(d).hexdigest()==m['sha256'] and m['row_count_matches']
        ref=list(csv.DictReader(d.decode('utf-8-sig').splitlines()));assert len(ref)==m['native_video_count']
        for cam in (0,2):
            rec=f'{key}-{cam}';z=np.load(a.artifacts/'17259429570'/(rec+'.npz'));f=z['frames'];assert int(z['count'])==len(ref) and np.array_equal(f,np.arange(0,len(ref),4))
            t=z['tracks'][:,0];ids=[f'{rec}-{i}' for i in f]
            for j,chain in audit.CHAINS.items():
                side='Left' if j.startswith('left') else 'Right'
                r=[abs(math.degrees(float(ref[i][f'{side}_Elbow_Flexion_Extension[rad]']))) for i in f]
                b=np.array([angle(p['blend'][i].get(j)) for i in ids],dtype=float)
                raw,e,v,w,_=personalized(t[:,:,3:6],t[:,:,6],chain);h,_=hybrid(b,raw,e,v,w,'residual')
                data[j].extend(zip(ids,r,b,h))
    out={'scope':'Leave-one-subject-out decision calibration only, historical upstream estimator selection exposure, no fully independent validation. Clinical reference remains 60–100°; output angles remain frozen. No production approval.','joints':{}}
    for j,records in data.items():
        ids,r,b,h=zip(*records);r,b,h=map(np.array,(r,b,h));sub=np.array([i.split('-')[0] for i in ids]);assert len(set(ids))==len(ids)==10072 and set(ids)==set(p['blend'])
        policies={}
        for mode,x in [('frozen',b),('residual',h)]:
            rows=[];folds={}
            for s in sorted(set(sub)):
                train=sub!=s;test=sub==s
                chosen=choose(x[train],r[train],b[train],sub[train])
                lo,hi=chosen or (60,100)
                # If no training-safe gain, preserve frozen categories, not residual.
                src=x if chosen else b
                rr=[]
                for i in np.flatnonzero(test):
                    base=angle(float(b[i]));alt=angle(float(src[i]))
                    cat=None if base is None or alt is None else (2 if alt<lo or alt>hi else 1)
                    rr.append(dict(id=ids[i],reference_deg=float(r[i]),baseline_deg=base,candidate_deg=base,baseline_category=category(j,base),candidate_category=cat))
                rows+=rr;folds[s]={'chosen':list(chosen) if chosen else None,'training_subjects':sorted(set(sub[train])),'held_out':audit.summary(j,rr)}
            policies[mode]={'all':audit.summary(j,rows),'folds':folds}
        out['joints'][j]=policies
    a.out.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    for j,m in out['joints'].items():
        for mode,v in m.items():
            b,c=v['all']['baseline'],v['all']['candidate']
            print(j,mode,'recall',round(b['elevated_recall_pct_all'],2),round(c['elevated_recall_pct_all'],2),'false',round(b['false_elevated_pct_all_low'],2),round(c['false_elevated_pct_all_low'],2),'exact',round(b['exact_pct_all'],2),round(c['exact_pct_all'],2),'folds',{s:f['chosen'] for s,f in v['folds'].items()})
if __name__=='__main__':main()

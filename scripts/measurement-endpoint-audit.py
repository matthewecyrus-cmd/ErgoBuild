"""No-inference cross-cohort validation of parent-first resizing and
endpoint-only elbow flexion. Fixed rules, no reference tuning.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
from measurement_temporal_refiner import flexion,parent_first_projection,endpoint_flexion
HEAVY={('Crouching',0):17799950529,('Crouching',2):17798963414,('SideOverhead',0):17799776022,('SideOverhead',2):17800475457}
def rows(root,key,frames,n):
    m=json.loads((root/'manifest.json').read_text())[key];b=(root/(key+'.csv')).read_bytes()
    assert hashlib.sha256(b).hexdigest()==m['sha256']
    d=list(csv.DictReader(b.decode('utf-8-sig').splitlines()));assert len(d)==n
    return {side:np.abs(np.array([math.degrees(float(d[int(f)][side.capitalize()+'_Elbow_Flexion_Extension[rad]'])) for f in frames])) for side in ('left','right')}
def measure(p,c,chains,ref):
    out={};q=parent_first_projection(p,c,chains.values())
    for side,idx in chains.items():
        raw=flexion(p,idx);projection=flexion(q,idx)
        low,mask,n=endpoint_flexion(p,c,idx)
        all_,mask2,_=endpoint_flexion(p,c,idx,low_only=False)
        out[side]={'ref':ref[side],'pred':{'raw':raw,'projection':projection,'low_endpoint':low,'all_endpoint':all_},'low_replaced':int(mask.sum()),'all_replaced':int(mask2.sum()),'anchors':n}
    return out
def metrics(r,p):
    ok=np.isfinite(r)&np.isfinite(p);e=np.sort(abs(r[ok]-p[ok]));hi=np.isfinite(r)&((r<60)|(r>100));lo=np.isfinite(r)&~hi;ph=(p<60)|(p>100)
    return {'mae':float(e.mean()),'p90':float(e[math.ceil(.9*len(e))-1]),'coverage_pct':float(100*ok.sum()/len(r)),'exact_pct_all':float(100*(ok&(ph==hi)).sum()/len(r)),'elevated_recall_pct':float(100*(hi&ok&ph).sum()/hi.sum()) if hi.any() else None,'false_elevated_pct_all_low':float(100*(lo&ok&ph).sum()/lo.sum()) if lo.any() else None}
def group(records):
    out={}
    for side in ('left','right'):
        rr=np.concatenate([x[1][side]['ref'] for x in records])
        out[side]={m:metrics(rr,np.concatenate([x[1][side]['pred'][m] for x in records])) for m in ('raw','projection','low_endpoint','all_endpoint')}
        out[side]['replacement_counts']={k:sum(x[1][side][k] for x in records) for k in ('low_replaced','all_replaced','anchors')}
    return out
def main():
    ap=argparse.ArgumentParser()
    for a in ('artifacts','out'):ap.add_argument('--'+a,type=Path,required=True)
    a=ap.parse_args();heavy=[];full=[]
    for (t,c),aid in HEAVY.items():
        f=a.artifacts/str(aid)/f'4827-{t}-{c}-heavy.npz';z=np.load(f);n=int(z['count']);assert np.array_equal(z['frames'],np.arange(n))
        ref=rows(a.artifacts/'head-hand-reference',t,z['frames'],n)
        heavy.append((t+f'-{c}',measure(z['world'],z['confidence'],{'left':(11,13,15),'right':(12,14,16)},ref)))
    for f in sorted((a.artifacts/'17259429570').glob('*.npz')):
        z=np.load(f);key=f.stem.rsplit('-',1)[0];n=int(z['count']);assert np.array_equal(z['frames'],np.arange(0,n,4))
        ref=rows(a.artifacts/'dof',key,z['frames'],n)
        full.append((f.stem,measure(z['tracks'][:,0,:,3:6],z['tracks'][:,0,:,6:7],{'left':(0,2,4),'right':(1,3,5)},ref)))
    report={'scope':'Same-camera frozen landmark streams, 0.65 confidence, per-recording medians from at least 20 anchor frames for endpoint rules. Raw fallback if geometry infeasible; no missing-angle replacement. Projection uses available confident length samples. Not reference fitted or production approved. Heavy and Full cohorts have different subjects/models; never pool. Anatomical magnitude reference, component band only.',
     'native_heavy':{'all':group(heavy),'by_recording':{x[0]:group([x]) for x in heavy}},
     'cached_full':{'all':group(full),'by_task':{t:group([x for x in full if t in x[0]]) for t in ('Crouching','Lifting','SideOverhead')},'by_subject':{s:group([x for x in full if x[0].startswith(s)]) for s in ('4509','4612','4665','4687')}}}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name in ('native_heavy','cached_full'):
        for side,v in report[name]['all'].items():
            print(name,side, {m:{k:round(s[k],2) for k in ('mae','p90','exact_pct_all','elevated_recall_pct','false_elevated_pct_all_low')} for m,s in v.items() if m!='replacement_counts'},v['replacement_counts'])
if __name__=='__main__':main()

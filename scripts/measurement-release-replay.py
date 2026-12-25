"""Evaluate the newly supplied conservative category policy on locked real COMFI
predictions. No new inference, no threshold fitting, no cross-camera fusion.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
from measurement_release_gate import JOINTS,STREAM,angle,category,conservative_category,audit
FIELDS={'leftElbow':'Left_Elbow_Flexion_Extension','rightElbow':'Right_Elbow_Flexion_Extension','leftKnee':'Left_Knee_Flexion_Extension','rightKnee':'Right_Knee_Flexion_Extension'}
def main():
    ap=argparse.ArgumentParser()
    for x in ('artifacts','dof','out'):ap.add_argument('--'+x,type=Path,required=True)
    a=ap.parse_args()
    manifest=json.loads((a.dof/'manifest.json').read_text())
    p=a.artifacts/'17234629522'/'locked-predictions.json';pred=json.loads(p.read_text())
    ids=set();rows=[];control=[]
    for key,m in manifest.items():
        data=(a.dof/(key+'.csv')).read_bytes()
        if hashlib.sha256(data).hexdigest()!=m['sha256'] or not m['row_count_matches']:raise ValueError('reference manifest mismatch')
        dof=list(csv.DictReader(data.decode('utf-8-sig').splitlines()))
        if len(dof)!=m['native_video_count']:raise ValueError('native count mismatch')
        for camera in (0,2):
            for f in range(0,len(dof),4):
                fid=f'{key}-{camera}-{f}';ids.add(fid)
                for j,d in FIELDS.items():
                    r=abs(math.degrees(float(dof[f][d+'[rad]'])))
                    b,alt=('blend','expanded') if 'Elbow' in j else ('expanded','blend')
                    x,y=angle(pred[b][fid].get(j)),angle(pred[alt][fid].get(j))
                    row={'id':fid,'joint':j,'reference_stream':STREAM,'reference_deg':r,'baseline_deg':x,'candidate_deg':x,'baseline_category':category(j,x),'candidate_category':category(j,x)}
                    control.append(row)
                    rows.append({**row,'candidate_category':conservative_category(j,x,y)})
    if len(ids)!=10072 or any(set(pred[k])!=ids for k in ('expanded','blend')):raise ValueError('frozen ID set mismatch')
    result={'artifact_id':17234629522,'predictions_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
      'reference_artifact_id':17863356716,'policy':'fixed max category between frozen backbone and alternate; no degree changes or missing-backbone fallback',
      'baseline_self_control':audit(control,ids),'candidate':audit(rows,ids)}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for j,v in result['candidate']['joints'].items():
        b,c=v['all']['baseline'],v['all']['candidate']
        print(j,'exact',round(b['exact_pct_all'],2),round(c['exact_pct_all'],2),'recall',round(b['elevated_recall_pct_all'],2),round(c['elevated_recall_pct_all'],2),'false elevated',round(b['false_elevated_pct_all_low'],2),round(c['false_elevated_pct_all_low'],2),'failures',v['all']['failures'])
    print('Production approved:',result['candidate']['production_approved'])
if __name__=='__main__':main()

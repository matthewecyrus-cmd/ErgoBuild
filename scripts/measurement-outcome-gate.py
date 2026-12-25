import argparse,json
from pathlib import Path
from measurement_outcome_gate import joined_csv,full_evaluation,digest
def main():
    p=argparse.ArgumentParser();p.add_argument('--historical');p.add_argument('--sha256');p.add_argument('--refs');p.add_argument('--preds');p.add_argument('--manifest');p.add_argument('--manifest-sha256');p.add_argument('--out',required=True)
    a=p.parse_args()
    if a.historical:
        if not a.sha256 or any([a.refs,a.preds,a.manifest,a.manifest_sha256]):p.error('historical requires --sha256 only')
        out=joined_csv(a.historical,a.sha256)
    else:
        if not all([a.refs,a.preds,a.manifest,a.manifest_sha256]):p.error('full evaluation requires --refs --preds --manifest --manifest-sha256')
        if digest(a.manifest)!=a.manifest_sha256:raise ValueError('policy manifest lock mismatch')
        out=full_evaluation(a.refs,a.preds,json.loads(Path(a.manifest).read_text()));out['manifest_sha256']=a.manifest_sha256
    Path(a.out).write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    print(out['scope'], 'promotion:',out['promotion_approved'])
if __name__=='__main__':main()

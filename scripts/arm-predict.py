"""Blind arm predictions. No reference data. Preserve previous development masks."""
from pathlib import Path
import numpy as np,json,hashlib
def read(f):return json.loads(Path(f).read_text())
def fuse(k,seq,limb,compact,old=None):
    if k.endswith('Elbow'):
        if old is None:x=(seq[0]+limb[0]+compact[0])/3
        elif k=='leftElbow':x=(seq[0]+compact[0]+2*old)/4
        else:x=(seq[0]+limb[0]+old)/3
        return float(np.clip(x+1+2*np.tanh((x-65)/10),0,180))
    x=(seq[1]+limb[1])/2
    if old is not None:x=(x+old)/2
    return float(np.clip(x-1+np.tanh((x-65)/15),-180,180))
def run(tag):
    mode='all' if tag=='independent' else 'loo'
    seq,limb,compact=[read(f'{model}-{mode}.json') for model in ('seqarm','limb','compact')]
    assert set(seq)==set(limb)==set(compact)
    pred=read('palm-replay.json') if tag=='development' else {i:{} for i in seq}
    assert set(seq)==set(pred)
    root=Path('independent') if mode=='all' else Path('.')
    count=0
    for file in sorted((root/'arms').glob('*.npz')):
        if file.stem+'-0' not in pred:continue
        a=np.load(file)
        for f,v in zip(a['frames'],a['tracks']):
            i=file.stem+'-'+str(f)
            count+=1
            for k in ('leftElbow','rightElbow','rightUpper'):
                if tag=='development' and k not in pred[i]:continue
                side=int(k.startswith('right'))
                if not np.isfinite(v[[side,side+2,side+4]]).all():continue
                pred[i][k]=fuse(k,seq[i][k],limb[i][k],compact[i][k],pred[i].get(k))
    assert count==len(seq)
    path=Path(tag+'-arms.json')
    path.write_text(json.dumps(pred,sort_keys=True,allow_nan=False))
    print(path,count,hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=='__main__':
    for tag in ('independent','standalone','development'):run(tag)

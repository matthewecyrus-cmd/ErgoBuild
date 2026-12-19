"""More COMFI training examples and a reach-based ablation. One view per sample."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import numpy as np
import expanded_train as base
from segment import labels
import reach_arm,compact_arm,limb,sequence_arm

CONFIG={**base.FEATURES,'reach':reach_arm.features}


def records():
    for extra in (False,True):
        for root,s,t,c in base.recordings(extra):
            yield root,s,t,c,'extra' if extra else 'base'
    for s in ('1012','1118','1508'):
        for t in ('Crouching','SideOverhead','FrontOverhead','Hammering','QuickLifting'):
            if s=='1012' and t=='FrontOverhead':
                continue
            for c in ((4,6) if t in base.ORIGINAL else (0,2)):
                yield Path(f'broader-{s}-{t}'),s,t,c,'broader'


def cache(stage):
    for folder in ('broader-cache','reach-cache'):
        Path(folder).mkdir(exist_ok=True)
    for root,s,t,c,group in records():
        if (group=='broader')!=(stage=='broader'):
            continue
        assert s in base.BASE
        name=f'{s}-{t}-{c}'
        for d in ['arms','tracks']:
            assert (root/d/'model.sha256').read_bytes()==Path(d,'model.sha256').read_bytes()
        a,b=(np.load(root/d/(name+'.npz')) for d in ['arms','tracks'])
        np.testing.assert_array_equal(a['frames'],b['frames'])
        np.testing.assert_array_equal(b['frames'],np.arange(0,int(b['count']),4))
        folder='geometry' if t in base.ORIGINAL else ('broader-geometry' if group=='broader' else 'expanded-geometry')
        p=np.load(Path(folder,f'{s}-{t}.npz'))['points']
        assert len(a['tracks'])==len(b['tracks'])==len(p)
        for side in (0,1):
            target=labels(p,side)
            args=a['tracks'],b['tracks'],side
            if group=='broader':
                np.savez(f'broader-cache/{name}-{side}.npz',y=target,
                         **{k:f(*args) for k,f in base.FEATURES.items()})
            np.savez(f'reach-cache/{name}-{side}.npz',y=target,reach=reach_arm.features(*args))
        print(name,len(p),flush=True)


def train(model):
    data=[]
    for _,s,t,c,group in records():
        folder='reach-cache' if model=='reach' else group+'-cache'
        for side in (0,1):
            with np.load(Path(folder,f'{s}-{t}-{c}-{side}.npz')) as z:
                x,y=z[model],z['y']
                data.append((s,x,y[:,:2] if model in ('compact','reach') else y,side,[]))
    assert len(data)==296 and {r[0] for r in data}==set(base.BASE)
    if model in ('compact','reach'):
        compact_arm.train('reach' if model=='reach' else 'broader',data)
    elif model=='limb':
        limb.train('broader',data)
    elif model=='seqarm':
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda seed:sequence_arm.train(data,'broader',seed),(78,79)))
    else:
        raise ValueError(model)


if __name__=='__main__':
    if sys.argv[1]=='cache':
        cache(sys.argv[2])
    else:
        train(sys.argv[1])

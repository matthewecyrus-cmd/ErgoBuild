"""Retrain all three arm networks with extra trials for existing training people."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import compact_arm, limb, sequence_arm
from segment import labels
import sys

BASE='1012 1118 1508 1602 1847 2112 2198 2307 3361 4162 4216 4279 4509 4612 4665 4687'.split()
ORIGINAL=['Crouching','Lifting','SideOverhead']
EXTRA=['FrontOverhead','QuickLifting','Hammering']
FEATURES={'compact':compact_arm.representation,'limb':limb.features,'seqarm':sequence_arm.rep}


def recordings(extra):
    if not extra:
        for subject in BASE:
            for task in ORIGINAL:
                for cam in (0,2):
                    yield Path('.'),subject,task,cam
    else:
        for s in ('4665','4687'):
            for task in ORIGINAL+EXTRA:
                sub='4612' if s=='4687' and task=='FrontOverhead' else s
                for cam in ((4,6) if task in ORIGINAL else (0,2)):
                    yield Path(f'expanded-{sub}-{task}'),sub,task,cam


def cache(extra):
    folder=Path('extra-cache' if extra else 'base-cache')
    folder.mkdir(exist_ok=True)
    for root,s,t,c in recordings(extra):
        name=f'{s}-{t}-{c}'
        assert s in BASE
        for d in ['arms','tracks']:
            if extra:
                assert (root/d/'model.sha256').read_bytes()==Path(d,'model.sha256').read_bytes()
        a,b=(np.load(root/d/(name+'.npz')) for d in ['arms','tracks'])
        np.testing.assert_array_equal(a['frames'],b['frames'])
        np.testing.assert_array_equal(b['frames'],np.arange(0,int(b['count']),4))
        p=np.load(Path('geometry' if t in ORIGINAL else 'expanded-geometry',f'{s}-{t}.npz'))['points']
        assert len(a['tracks'])==len(b['tracks'])==len(p)
        for side in (0,1):
            data={k:f(a['tracks'],b['tracks'],side) for k,f in FEATURES.items()}
            np.savez(folder/f'{name}-{side}.npz',y=labels(p,side),**data)
        print(name,len(p),flush=True)


def train(model,tag):
    assert model in FEATURES
    data=[]
    for extra in ([False,True] if tag=='expanded' else [False]):
        for _,s,t,c in recordings(extra):
            for side in (0,1):
                path=Path('extra-cache' if extra else 'base-cache',f'{s}-{t}-{c}-{side}.npz')
                with np.load(path) as r:
                    x,y=r[model],r['y']
                    data.append((s,x,y[:,:2] if model=='compact' else y,side,[]))
    assert {r[0] for r in data}==set(BASE)
    assert len(data)==(240 if tag=='expanded' else 192)
    if model=='compact':compact_arm.train(tag,data)
    if model=='limb':limb.train(tag,data)
    if model=='seqarm':
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda seed:sequence_arm.train(data,tag,seed),(78,79)))


if __name__=='__main__':
    if sys.argv[1]=='cache':
        cache({'base':False,'extra':True}[sys.argv[2]])
    else:
        assert sys.argv[2] in ('expanded','matched')
        train(*sys.argv[1:])

"""Single-trial inference from the six previously fitted COMFI networks. No references."""
from pathlib import Path
import hashlib,json,runpy,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
import compact_arm,limb,sequence_arm
from single_arm_review import predict,KEYS
HERE=Path(__file__).resolve().parent
seq=runpy.run_path(str(HERE/'seqarm-replay.py'))['predict']
lim=runpy.run_path(str(HERE/'limb-replay.py'))['predict']
ORIGINAL=('Lifting','Crouching','SideOverhead')
ADDITIONAL=('FrontOverhead','QuickLifting','Hammering')
SUBJECTS=('4801','4827')
EXTERNAL='PM_000 PM_012 PM_023 PM_032 PM_039 PM_101 PM_109 PM_114 PM_122'.split()


def load_models():
    return {name:[dict(np.load(f'{name}-all-{seed}.npz')) for seed in seeds]
            for name,seeds in [('seqarm',[78,79]),('limb',[70,71]),('compact',[87,88])]}


def infer(a,b,models):
    values=np.empty((len(a),3,5))
    for side in (0,1):
        s=seq(sequence_arm.rep(a,b,side),models['seqarm'])
        l=lim(limb.features(a,b,side),models['limb'])
        x=compact_arm.representation(a,b,side)
        preds=[]
        for p in models['compact']:
            z=np.clip(np.nan_to_num((x-p['mu'])/p['sd']),-4,4)
            preds.append(compact_arm.api['original']['forward'](z,[p[f'w{i}'] for i in range(6)])*p['scale']+p['center'])
        c=gaussian_filter1d(np.mean(preds,0),.55,axis=0,mode='nearest')
        for j in range(side+1):
            values[:,side+j]=np.column_stack((s[:,j::2],l[:,j::2],c[:,j]))
    return predict(values,b,'motion')


def run(group):
    models=load_models()
    out={}
    if group in ('research','alternate'):
        for name in EXTERNAL:
            d=np.load(Path(group)/(name+'.npz'))
            assert np.array_equal(d['frames'],np.arange(0,int(d['count']),3))
            out[name]=dict(count=int(d['count']),rows=infer(d['a'],d['b'],models))
    else:
        assert group in ('control','views','activities')
        for sub in SUBJECTS:
            for task in ADDITIONAL if group=='activities' else ORIGINAL:
                root=Path('independent') if group=='control' else Path('frozen-'+sub+'-'+task)
                for folder in ('arms','tracks'):
                    assert (root/folder/'model.sha256').read_bytes()==(Path('independent')/folder/'model.sha256').read_bytes()
                for cam in (4,6) if group=='views' else (0,2):
                    name=f'{sub}-{task}-{cam}'
                    a,b=[np.load(root/folder/(name+'.npz')) for folder in ('arms','tracks')]
                    assert np.array_equal(a['frames'],b['frames'])
                    assert np.array_equal(b['frames'],np.arange(0,int(b['count']),4))
                    out[name]=dict(count=int(b['count']),rows=infer(a['tracks'],b['tracks'],models))
    file=Path('frozen-'+group+'.json')
    file.write_text(json.dumps(out,sort_keys=True,allow_nan=False))
    print(group,hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
    if group=='control':
        old=json.loads(Path('single-review.json').read_text())['motion']
        flat={name+'-'+str(j*4):row for name,t in out.items() for j,row in enumerate(t['rows'])}
        assert flat.keys()==old.keys()
        assert all(flat[i].keys()==old[i].keys() for i in flat)
        delta=max(abs(v-old[i][k]) for i,row in flat.items() for k,v in row.items())
        print('Largest control difference',delta,flush=True)
        assert delta<.001


if __name__=='__main__':
    for group in sys.argv[1:]:
        run(group)

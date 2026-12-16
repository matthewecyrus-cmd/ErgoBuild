"""Pool all four previously examined development subjects, never fresh test labels."""
from pathlib import Path
import importlib.util,json,statistics
p=Path(__file__).with_name('frozen-sequence-validation.py')
spec=importlib.util.spec_from_file_location('frozen',p);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
m=f.m;s=f.s
NAMES=('full_base','video_raw','full_reverse','heavy_forward','heavy_reverse','directional_fused','directional_smooth','motion_learned_smooth','motion_directional_1hz','motion_forward_dense','motion_directional_dense')
rows=[];subs=set();asset=set();counts={}
for d in sorted(Path('directional-artifacts').glob('RTMW3D-directional-*')):
 rr,sub=f.read_rows(d/'temporal-predictions.json')
 assert sub in f.DEV and sub not in subs
 assert d.name=='RTMW3D-directional-'+sub
 subs.add(sub);asset.add((d/'model-sha256.txt').read_text())
 counts[sub]={'frames':len(rr),'anchors':sum(r['anchorFrame'] for r in rr),'denseAnchors':sum(r['denseAnchorFrame'] for r in rr)}
 rows.extend(f.attach(rr,d/'temporal-reference.json'))
assert subs==f.DEV and len(asset)==1 and len(rows)==len({r['id'] for r in rows})
pred={n:{r['id']:{k:v for k in m.KEYS if (v:=m.read_angle(r,n,k)) is not None} for r in rows} for n in NAMES}
methods=f.summarize(rows,pred)
for n,result in methods.items():
 v=result['overall']
 print('DIRECTIONAL_POOLED',n,'macro_MAE',round(statistics.mean(q['mae'] for q in v.values()),3),'macro_coverage',round(statistics.mean(q['coverage'] for q in v.values()),4),'gates',sum(q['finalPass'] for q in v.values()),flush=True)
f.dump('directional-development-report.json',{'scope':'development-only ablation; not untouched or independent end-to-end validation','subjects':sorted(subs),'counts':counts,'methods':methods})

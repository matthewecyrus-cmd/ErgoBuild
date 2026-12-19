"""Verify that review-only improvements do not silently change accepted estimates."""
from pathlib import Path
import json,numpy as np
from occlusion_review import occlusion_screen as motion_screen
from arm_support import fit
from external_arm_score import keys
model=fit()
prior=json.loads(Path('independent-arms.json').read_text())
count=0
for path in sorted(Path('independent/arms').glob('*.npz')):
    a=np.load(path);b=np.load(Path('independent/tracks')/path.name)
    src=[prior[path.stem+'-'+str(i)] for i in a['frames']]
    r=motion_screen(a['tracks'],b['tracks'],src,model)
    assert not r['review'] and src==r['automatic']==r['angles']
    count+=len(src)
assert count==len(prior)==5454
print(count,'previously evaluated COMFI samples unchanged')
for root in ('research','alternate'):
    total=0
    for path in sorted(Path(root).glob('*.npz')):
        d=np.load(path)
        # Supply the full input key mask without using the reference.
        mask=[dict.fromkeys(keys,0.) for _ in d['frames']]
        r=motion_screen(d['a'],d['b'],mask,model,None if root=='research' else np.load(Path('contrast/18')/path.name)['grids'])
        assert r['review'] and not any(r['automatic'])
        assert len(r['angles'])==len(r['lowVisibility'])==len(r['automatic'])==len(mask)
        total+=len(mask)
    assert total==9206
    print(root,total,'research samples withheld from automatic scoring')

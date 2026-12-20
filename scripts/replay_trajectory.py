"""Run in a fresh directory with the numbered, digest-pinned COMFI ZIPs."""
import hashlib
import json
from pathlib import Path
import zipfile
from replay_expanded_arms import HERE,run,unpack
from replay_single_review import archives
from single_arm_review import replay


def manifest(name):
    return json.loads((HERE.parent/'validation'/(name+'.json')).read_text())


def restore():
    for number,spec in {**archives,**manifest('frozen-artifacts')}.items():
        folder=spec.get('folder',spec.get('dir'))
        if folder in ('research','alternate','reference'):
            continue
        file=Path(number+'.zip')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=spec['sha256']:
            raise ValueError(number)
        with zipfile.ZipFile(file) as z:
            for entry in z.namelist():
                if entry.endswith(('.npz','.json','.sha256')):
                    dest=Path(folder,entry)
                    if dest.exists() and dest.read_bytes()!=z.read(entry):
                        raise ValueError(f'Conflicting data at {dest}')
                    z.extract(entry,folder)
    for tag in ('expanded','broader'):
        unpack(manifest(tag+'-inputs'))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Replay requires assertions enabled')
    restore()
    original=replay('independent',[f'17318685423/{name}-all.json' for name in ('seqarm','limb','compact')])
    Path('single-review.json').write_text(json.dumps(original))
    run('frozen_view_predict.py','control','views','activities')
    for part in ('base','extra'):
        run('expanded_train.py','cache',part)
    for part in ('original','broader'):
        run('broader_fit.py','cache',part)
    # Limit concurrent training to the two seeds of one model.
    for model in ('compact','limb','seqarm'):
        run('expanded_train.py',model,'expanded')
    run('expanded_eval.py','expanded')
    for model in ('compact','limb','seqarm','reach'):
        run('broader_fit.py',model)
    run('broader_review.py')
    run('broader_score.py')
    run('trajectory_arm.py')
    run('trajectory_review.py')
    run('audit_trajectory.py')

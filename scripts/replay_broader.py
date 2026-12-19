"""Run from the data directory after replay_expanded_arms.py."""
from concurrent.futures import ThreadPoolExecutor
import json
from replay_expanded_arms import HERE, unpack, run


def train(name):
    run('broader_fit.py',name)


if __name__=='__main__':
    manifest=json.loads((HERE.parent/'validation'/'broader-inputs.json').read_text())
    if len(manifest)!=15:
        raise ValueError('Incomplete input manifest')
    unpack(manifest)
    for part in ('original','broader'):
        run('broader_fit.py','cache',part)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(train,('compact','limb','seqarm','reach')))
    run('broader_review.py')
    run('broader_score.py')

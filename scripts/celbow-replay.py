"""Replay compact-elbow predictions for independent holdout."""
from compact_elbow import *

def replay_independent(root='.', mode='all'):
    result = {}; nets = {}
    for sub, x, _, side, ids in dataset(root, False):
        if mode == 'all':
            assert sub in ('4801', '4827')
            tag = mode
        else:
            if sub not in api['test'] | api['second']: continue
            tag = sub
        if tag not in nets:
            nets[tag] = [dict(np.load(f'celbow-{tag}-{s}.npz'))
                         for s in [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]]
        preds = []
        for p in nets[tag]:
            z = np.clip(np.nan_to_num((x - p['mu']) / p['sd']), -4, 4)
            # Determine number of weight arrays (8 for 4-layer, 6 for 3-layer)
            nw = max(i for i in range(20) if f'w{i}' in p) + 1
            weights = [p[f'w{i}'] for i in range(nw)]
            # Generic forward pass: ReLU hidden layers, linear output
            h = z
            for layer in range(0, nw - 2, 2):
                h = np.maximum(h @ weights[layer] + weights[layer + 1], 0)
            h = h @ weights[-2] + weights[-1]  # output layer (linear)
            preds.append(h * p['scale'] + p['center'])
        y = gaussian_filter1d(np.mean(preds, 0), .55, axis=0, mode='nearest')
        for i, v in zip(ids, y):
            row = result.setdefault(i, {})
            row[keys[side]] = [float(v[0])]
    if mode != 'all':
        assert len(result) == 21042
    Path('celbow-' + mode + '.json').write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    import sys
    replay_independent(*sys.argv[1:])

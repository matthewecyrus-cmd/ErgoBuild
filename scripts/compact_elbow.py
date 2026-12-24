"""Dedicated elbow regressor. Single output per side — no multi-task conflict
with upper-arm pitch. Full spatial features (920 dims including temporal context
at 3-frame and 10-frame horizons), symmetric Huber loss, and 8-seed ensemble.
Outputs only the same-side elbow angle."""
from segment import *
from spatial import features as spatial_features

def representation(a, b, side):
    g = local(geom(a, b, side), .65)
    # Full spatial features: confidence + pooled view + view-difference + temporal context
    z = spatial_features(b, side)
    chunks = [g, z, local(g, 2.5) - g, np.gradient(local(g, 1.3), axis=0)]
    for k in (2, 6):
        l, r = [g[np.clip(np.arange(len(g)) + j, 0, len(g) - 1)] for j in (-k, k)]
        chunks.extend([r - l, (l + r) / 2 - g])
    return np.column_stack([*chunks, np.full(len(g), side)]).astype('f')


def dataset(root='.', train=True):
    for path in sorted((Path(root) / 'arms').glob('*.npz')):
        a = np.load(path); b = np.load(Path(root) / 'tracks' / path.name)
        assert np.array_equal(a['frames'], b['frames']) and np.all(np.diff(a['frames']) == 4)
        name = path.stem
        if train:
            p = np.load('geometry/' + name.rsplit('-', 1)[0] + '.npz')['points']
        for side in (0, 1):
            x = representation(a['tracks'], b['tracks'], side)
            # Single output: elbow angle only (column 0 of labels)
            y = labels(p, side)[:, :1] if train else None
            yield name.split('-')[0], x, y, side, [name + '-' + str(i) for i in a['frames']]


def fit(x, y, sample_weights, seed):
    rng = np.random.default_rng(seed)
    # 384→192→1: ~2.4:1 first-layer compression for 920-dim spatial input
    size = [x.shape[1], 384, 192, 1]
    nlayers = len(size) - 1
    p = []
    for a, b in zip(size, size[1:]):
        p.extend([(rng.normal(size=(a, b)) * (1.5 / a) ** .5).astype('f'),
                   np.zeros(b, 'f')])
    m = [np.zeros_like(q) for q in p]
    v = [q.copy() for q in m]
    t = 0
    for epoch in range(36):
        lr = .0015 * (1 + np.cos(epoch * np.pi / 36)) / 2 + .00008
        for ids in np.array_split(rng.permutation(len(x)), 120):
            t += 1
            # Forward pass: input → hidden layers (ReLU + dropout) → output
            activations = [x[ids]]
            masks = []
            for layer in range(nlayers):
                wi = layer * 2
                h = activations[-1] @ p[wi] + p[wi + 1]
                if layer < nlayers - 1:  # hidden layers get ReLU + dropout
                    h = np.maximum(h, 0)
                    if layer == 0:  # dropout on first hidden layer only
                        msk = (rng.random(h.shape, dtype='f') > .1).astype('f') / .9
                        h = h * msk
                        masks.append(msk)
                    else:
                        masks.append(None)
                activations.append(h)
            # Loss gradient (symmetric Huber)
            e = np.nan_to_num(activations[-1] - y[ids])
            sign_weight = np.where(e > 0, 1.10, 1.0)
            sw = sample_weights[ids]
            grad = sw * sign_weight * e / np.sqrt(.012 + e * e) / len(ids)
            # Backward pass
            grads = []
            for layer in range(nlayers - 1, -1, -1):
                wi = layer * 2
                grads.insert(0, grad.sum(0))               # bias gradient
                grads.insert(0, activations[layer].T @ grad) # weight gradient
                if layer > 0:
                    grad = (grad @ p[wi].T) * (activations[layer] > 0)
                    if masks[layer - 1] is not None:
                        grad = grad * masks[layer - 1]
            # Adam update
            for i, g in enumerate(grads):
                m[i] *= .9; m[i] += .1 * g
                v[i] *= .999; v[i] += .001 * g * g
                p[i] -= lr * (m[i] / (1 - .9 ** t) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-7) + .003 * p[i])
    return p


def train(tag, data):
    held = api['second'] if tag == 'forward' else api['test'] if tag == 'reverse' else {tag}
    tr = [row for row in data if row[0] not in held]
    assert not held.intersection(r[0] for r in tr)
    a = np.vstack([r[1] for r in tr]); y = np.vstack([r[2] for r in tr])
    mu = np.nanmean(a, 0); sd = np.maximum(.005, np.nanstd(a, 0))
    x = np.clip(np.nan_to_num((a - mu) / sd), -4, 4)
    center = np.nanmean(y, 0); scale = np.nanstd(y, 0)

    # Uniform sample weights (angle-balanced weighting tested in fast harness,
    # showed no improvement on its own and degraded when combined with symmetric loss)
    sample_weights = np.ones((len(y), 1), dtype='f')

    def run(seed):
        w = fit(x, (y - center) / scale, sample_weights, seed)
        np.savez(f'celbow-{tag}-{seed}.npz', mu=mu, sd=sd, center=center, scale=scale,
                 **{f'w{i}': q for i, q in enumerate(w)})
        print(tag, seed, len(x), flush=True)

    # 8-seed ensemble to fit CI budget with wider network
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, [100, 101, 102, 103, 104, 105, 106, 107]))


def replay(root='.', mode='loo'):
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
                         for s in [100, 101, 102, 103, 104, 105, 106, 107]]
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
            # Single output: only the elbow angle for this side
            row[keys[side]] = [float(v[0])]
    if mode != 'all':
        assert len(result) == 21042
    Path('celbow-' + mode + '.json').write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        replay(*sys.argv[1:])
    else:
        data = list(dataset())
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda tag: train(tag, data),
                          sorted(api['test'] | api['second']) + ['all']))
        replay()

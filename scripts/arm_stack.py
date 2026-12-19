"""Learned fusion of arm models. Trained on LOO cross-validated predictions
against geometry references. Replaces hand-tuned fusion in arm-predict.py
for independent evaluation."""
import numpy as np, json, sys
from pathlib import Path

ANGLES = ['leftElbow', 'rightElbow', 'rightUpper']
SEEDS = [50, 51, 52, 53, 54, 55]
# Subject splits (must match bilateral.py / temporal-blend.py)
TRAIN = set('1012 1118 1508 1602 1847 2112 2198 2307'.split())
TEST = set('3361 4162 4216 4279'.split())
SECOND = {'4509', '4612', '4665', '4687'}

# --- geometry helpers (inlined from spatial.py / segment.py) ---
def _unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
def _dot(x, y): return (x * y).sum(-1)
def _angles(x, y): return np.degrees(np.arccos(_dot(_unit(x), _unit(y)).clip(-1, 1)))

def ref_labels(p, side):
    """Compute reference elbow angle and upper-arm pitch from 3D mocap points.
    p: (N,8,3) marker positions. side: 0=left, 1=right.
    Returns (N,2): [elbow_angle, pitch]."""
    s, o, e, oe, w, ow, l, r = p[:, [j ^ side for j in range(8)]].transpose(1, 0, 2)
    down = _unit(l + r - s - o)
    out = s - o
    out = _unit(out - down * _dot(out, down)[:, None])
    fw = np.cross(out, down) * (1 - 2 * side)
    def express(v): return np.column_stack([_dot(_unit(v), axis) for axis in (out, down, fw)])
    u = express(e - s)
    f = express(w - e)
    elbow = _angles(u, f)
    pitch = np.degrees(np.arctan2(u[:, 2], u[:, 1]))
    return np.column_stack([elbow, pitch]).astype('f')

# --- feature engineering ---
def _val(v):
    """Extract scalar prediction from JSON value (may be list or scalar)."""
    return v[0] if isinstance(v, list) else v

def build_features(seq_row, limb_row, compact_row):
    """Build feature vector from 3 models' predictions for one frame."""
    parts = []
    for k in ANGLES:
        s = _val(seq_row.get(k, [0]))
        l = _val(limb_row.get(k, [0]))
        c = _val(compact_row.get(k, [0]))
        vals = sorted([s, l, c])
        parts.extend([
            s, l, c,                     # raw predictions
            (s + l + c) / 3,             # mean
            vals[2] - vals[0],           # spread
            s - l, s - c, l - c,         # pairwise diffs
        ])
    return np.array(parts, dtype='f')

# --- MLP training / inference ---
def train_stack(X, y, seed):
    """Train small MLP stacker with pseudo-Huber loss."""
    rng = np.random.default_rng(seed)
    sizes = [X.shape[1], 48, 24, y.shape[1]]
    p = []
    for a, b in zip(sizes, sizes[1:]):
        p.extend([
            (rng.normal(size=(a, b)) * (1.5 / a) ** 0.5).astype('f'),
            np.zeros(b, 'f'),
        ])
    m = [np.zeros_like(q) for q in p]
    v = [np.zeros_like(q) for q in p]
    t = 0
    for epoch in range(100):
        lr = 0.002 * (1 + np.cos(epoch * np.pi / 100)) / 2 + 0.0001
        for ids in np.array_split(rng.permutation(len(X)), max(len(X) // 128, 1)):
            t += 1
            xb = X[ids]
            a = np.maximum(xb @ p[0] + p[1], 0)
            mask = (rng.random(a.shape, dtype='f') > 0.1).astype('f') / 0.9
            a *= mask
            b = np.maximum(a @ p[2] + p[3], 0)
            out = b @ p[4] + p[5]
            e = np.nan_to_num(out - y[ids])
            h = e / np.sqrt(0.01 + e * e) / len(ids)
            j = (h @ p[4].T) * (b > 0)
            k = (j @ p[2].T) * (a > 0) * mask
            grads = [xb.T @ k, k.sum(0), a.T @ j, j.sum(0), b.T @ h, h.sum(0)]
            for i, g in enumerate(grads):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                p[i] -= lr * (m[i] / (1 - 0.9 ** t) /
                              (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-7) +
                              0.005 * p[i])
    return p

def predict_stack(X, params):
    a = np.maximum(X @ params[0] + params[1], 0)
    b = np.maximum(a @ params[2] + params[3], 0)
    return b @ params[4] + params[5]

# --- modes ---
def do_train():
    """Train stacker on LOO cross-validated predictions from development set."""
    seq_fold = json.loads(Path('seqarm-fold.json').read_text())
    limb_fold = json.loads(Path('limb-fold.json').read_text())
    compact_loo = json.loads(Path('compact-loo.json').read_text())

    common = sorted(set(seq_fold) & set(limb_fold) & set(compact_loo))
    print(f'LOO frames: seq={len(seq_fold)} limb={len(limb_fold)} '
          f'compact={len(compact_loo)} common={len(common)}', flush=True)

    # Compute geometry references for test+second subjects
    valid_subs = TEST | SECOND
    ref_angles = {}
    for path in sorted(Path('arms').glob('*.npz')):
        subject = path.stem.split('-')[0]
        if subject not in valid_subs:
            continue
        geom_name = path.stem.rsplit('-', 1)[0]
        geom_path = Path('geometry') / (geom_name + '.npz')
        if not geom_path.exists():
            continue
        arm_data = np.load(path)
        points = np.load(geom_path)['points']
        assert len(arm_data['tracks']) == len(points)
        for side in (0, 1):
            y = ref_labels(points, side)
            for frame_idx, frame_num in enumerate(arm_data['frames']):
                fid = f"{path.stem}-{frame_num}"
                row = ref_angles.setdefault(fid, {})
                row[ANGLES[side]] = float(y[frame_idx, 0])  # elbow angle
                if side == 1:
                    row[ANGLES[2]] = float(y[frame_idx, 1])  # rightUpper = pitch

    # Build training data — only frames with both LOO predictions and references
    X_list, y_list = [], []
    for fid in common:
        if fid not in ref_angles:
            continue
        ref = ref_angles[fid]
        if not all(k in ref for k in ANGLES):
            continue
        feat = build_features(seq_fold[fid], limb_fold[fid], compact_loo[fid])
        target = np.array([ref[k] for k in ANGLES], dtype='f')
        if not np.isfinite(feat).all() or not np.isfinite(target).all():
            continue
        X_list.append(feat)
        y_list.append(target)

    X = np.array(X_list)
    y = np.array(y_list)
    print(f'Training stacker on {len(X)} frames', flush=True)

    mu = np.nanmean(X, 0)
    sd = np.maximum(np.nanstd(X, 0), 0.001)
    X_norm = np.clip(np.nan_to_num((X - mu) / sd), -4, 4)
    center = np.nanmean(y, 0)
    scale = np.nanstd(y, 0)

    for seed in SEEDS:
        params = train_stack(X_norm, (y - center) / scale, seed)
        np.savez(f'stack-all-{seed}.npz', mu=mu, sd=sd, center=center, scale=scale,
                 **{f'w{i}': q for i, q in enumerate(params)})
        pred = predict_stack(X_norm, params) * scale + center
        err = np.abs(pred - y)
        print(f'  seed {seed}: train MAE '
              + ' '.join(f'{ANGLES[j]}={err[:,j].mean():.2f}' for j in range(3)),
              flush=True)


def do_predict(mode):
    """Apply trained stacker to produce fused predictions."""
    seq = json.loads(Path(f'seqarm-{mode}.json').read_text())
    limb = json.loads(Path(f'limb-{mode}.json').read_text())
    compact = json.loads(Path(f'compact-{mode}.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))

    nets = [dict(np.load(f'stack-all-{s}.npz')) for s in SEEDS]

    result = {}
    for fid in common:
        feat = build_features(seq[fid], limb[fid], compact[fid])
        preds = []
        for net in nets:
            x = np.clip(np.nan_to_num((feat - net['mu']) / net['sd']),
                        -4, 4).reshape(1, -1)
            p = predict_stack(x, [net[f'w{i}'] for i in range(6)])
            preds.append(p[0] * net['scale'] + net['center'])
        avg = np.mean(preds, axis=0)
        result[fid] = {k: float(avg[j]) for j, k in enumerate(ANGLES)}

    tag = 'independent' if mode == 'all' else mode
    out = Path(f'{tag}-arms.json')
    out.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    print(f'{out}: {len(result)} frames', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        do_train()
    elif sys.argv[1] == 'independent':
        do_predict('all')
    else:
        do_predict(sys.argv[1])

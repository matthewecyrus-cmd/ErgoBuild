"""Learned linear fusion of arm models. Ridge regression on LOO cross-validated
predictions against geometry references. Linear model with strong
regularization to avoid MLP overfitting."""
import numpy as np, json, sys, math
from pathlib import Path

ANGLES = ['leftElbow', 'rightElbow', 'rightUpper']
TEST = set('3361 4162 4216 4279'.split())
SECOND = {'4509', '4612', '4665', '4687'}

# --- geometry helpers (from spatial.py / segment.py) ---
def _unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
def _dot(x, y): return (x * y).sum(-1)
def _angles(x, y): return np.degrees(np.arccos(_dot(_unit(x), _unit(y)).clip(-1, 1)))

def ref_labels(p, side):
    s, o, e, oe, w, ow, l, r = p[:, [j ^ side for j in range(8)]].transpose(1, 0, 2)
    down = _unit(l + r - s - o)
    out = s - o; out = _unit(out - down * _dot(out, down)[:, None])
    fw = np.cross(out, down) * (1 - 2 * side)
    def express(v): return np.column_stack([_dot(_unit(v), axis) for axis in (out, down, fw)])
    u = express(e - s); f = express(w - e)
    return np.column_stack([_angles(u, f), np.degrees(np.arctan2(u[:, 2], u[:, 1]))]).astype('f')

# --- features ---
def _extract(row, k):
    v = row.get(k)
    if v is None: return [0.0]
    return [float(x) for x in v] if isinstance(v, list) else [float(v)]

def build_features(seq_row, limb_row, compact_row):
    """21 features: per angle (seq_direct, seq_recon, limb_direct, limb_recon,
    compact_direct, direct_mean, direct_spread)."""
    parts = []
    for k in ANGLES:
        sv = _extract(seq_row, k)
        lv = _extract(limb_row, k)
        cv = _extract(compact_row, k)
        s0, s1 = sv[0], (sv[1] if len(sv) > 1 else sv[0])
        l0, l1 = lv[0], (lv[1] if len(lv) > 1 else lv[0])
        c0 = cv[0]
        directs = [s0, l0, c0]
        parts.extend([s0, s1, l0, l1, c0, np.mean(directs), max(directs) - min(directs)])
    return np.array(parts, dtype='f')

# --- Ridge regression ---
def ridge_fit(X, y, alpha):
    Xb = np.column_stack([X, np.ones(len(X))])
    I = np.eye(Xb.shape[1]); I[-1, -1] = 0
    return np.linalg.solve(Xb.T @ Xb + alpha * I, Xb.T @ y)

def ridge_predict(X, w):
    return np.column_stack([X, np.ones(len(X))]) @ w

# --- training ---
def do_train():
    seq_fold = json.loads(Path('seqarm-fold.json').read_text())
    limb_fold = json.loads(Path('limb-fold.json').read_text())
    compact_loo = json.loads(Path('compact-loo.json').read_text())
    common = sorted(set(seq_fold) & set(limb_fold) & set(compact_loo))
    print(f'LOO frames: {len(common)} common', flush=True)

    # Geometry references for test+second
    ref_angles = {}
    for path in sorted(Path('arms').glob('*.npz')):
        sub = path.stem.split('-')[0]
        if sub not in TEST | SECOND: continue
        geom = Path('geometry') / (path.stem.rsplit('-', 1)[0] + '.npz')
        if not geom.exists(): continue
        arm = np.load(path); pts = np.load(geom)['points']
        assert len(arm['tracks']) == len(pts)
        for side in (0, 1):
            y = ref_labels(pts, side)
            for fi, fn in enumerate(arm['frames']):
                fid = f"{path.stem}-{fn}"
                row = ref_angles.setdefault(fid, {})
                row[ANGLES[side]] = float(y[fi, 0])
                if side == 1: row[ANGLES[2]] = float(y[fi, 1])

    # Collect valid training rows
    fids, X_list, y_list, subs = [], [], [], []
    for fid in common:
        if fid not in ref_angles: continue
        ref = ref_angles[fid]
        if not all(k in ref for k in ANGLES): continue
        feat = build_features(seq_fold[fid], limb_fold[fid], compact_loo[fid])
        target = np.array([ref[k] for k in ANGLES], dtype='f')
        if not np.isfinite(feat).all() or not np.isfinite(target).all(): continue
        fids.append(fid)
        X_list.append(feat)
        y_list.append(target)
        subs.append(fid.split('-')[0])

    X = np.array(X_list); y = np.array(y_list); subs = np.array(subs)
    mu = np.mean(X, 0); sd = np.maximum(np.std(X, 0), 0.001)
    Xn = np.clip(np.nan_to_num((X - mu) / sd), -4, 4)
    print(f'Training on {len(X)} frames, {X.shape[1]} features', flush=True)

    # 2-fold CV to pick alpha per angle
    test_mask = np.isin(subs, list(TEST))
    second_mask = np.isin(subs, list(SECOND))
    best = {}
    for j, k in enumerate(ANGLES):
        best_p90 = 1e9
        for alpha in [0.1, 1, 5, 10, 50, 100, 500, 1000]:
            errs = []
            for tr, ev in [(test_mask, second_mask), (second_mask, test_mask)]:
                w = ridge_fit(Xn[tr], y[tr, j:j+1], alpha)
                p = ridge_predict(Xn[ev], w).ravel()
                errs.extend(np.abs(p - y[ev, j]).tolist())
            errs.sort()
            p90 = errs[math.ceil(0.9 * len(errs)) - 1]
            mae = np.mean(errs)
            print(f'  {k} alpha={alpha:>6}: CV MAE={mae:.2f} P90={p90:.2f}', flush=True)
            if p90 < best_p90:
                best_p90 = p90; best[k] = alpha
        print(f'  → {k} best alpha={best[k]} (CV P90={best_p90:.2f})', flush=True)

    # Final models on all data
    for j, k in enumerate(ANGLES):
        w = ridge_fit(Xn, y[:, j:j+1], best[k])
        pred = ridge_predict(Xn, w).ravel()
        err = np.abs(pred - y[:, j])
        err_s = np.sort(err)
        print(f'{k}: alpha={best[k]} train MAE={err.mean():.2f} '
              f'P90={err_s[math.ceil(0.9*len(err))-1]:.2f}', flush=True)
        np.savez(f'stack-{k}.npz', w=w, mu=mu, sd=sd)


def do_predict(mode):
    seq = json.loads(Path(f'seqarm-{mode}.json').read_text())
    limb = json.loads(Path(f'limb-{mode}.json').read_text())
    compact = json.loads(Path(f'compact-{mode}.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))
    models = {k: dict(np.load(f'stack-{k}.npz')) for k in ANGLES}

    result = {}
    for fid in common:
        feat = build_features(seq[fid], limb[fid], compact[fid])
        row = {}
        for k in ANGLES:
            m = models[k]
            x = np.clip(np.nan_to_num((feat - m['mu']) / m['sd']), -4, 4).reshape(1, -1)
            v = ridge_predict(x, m['w'])[0, 0]
            row[k] = float(np.clip(v, 0, 180) if k.endswith('Elbow') else np.clip(v, -180, 180))
        result[fid] = row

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

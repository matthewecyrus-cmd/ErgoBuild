"""Cross-camera fusion with learned bias correction.
Elbows: trimmed mean (drop 2 highest from 6 xcam predictions).
rightUpper: xcam average + bias correction learned from LOO data."""
import numpy as np, json, sys, math
from pathlib import Path

ANGLES = ['leftElbow', 'rightElbow', 'rightUpper']
TEST = set('3361 4162 4216 4279'.split())
SECOND = {'4509', '4612', '4665', '4687'}

# --- geometry helpers ---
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

# --- fusion ---
def val(v): return v[0] if isinstance(v, list) else v

def xcam_pair(fid):
    """Return the other-camera frame ID for cross-camera fusion."""
    parts = fid.split('-')
    cam = int(parts[2])
    parts[2] = str(2 - cam)
    return '-'.join(parts)

def fuse_frame(fid, seq, limb, compact, biases):
    """Fuse predictions for one frame using cross-camera averaging."""
    other = xcam_pair(fid)
    preds = {}
    for k in ANGLES:
        vals = [val(seq[fid].get(k, [0])), val(limb[fid].get(k, [0])),
                val(compact[fid].get(k, [0]))]
        if other in seq:
            vals.extend([val(seq[other].get(k, [0])), val(limb[other].get(k, [0])),
                         val(compact[other].get(k, [0]))])
        if k.endswith('Elbow'):
            # Trimmed: drop 2 highest, average rest
            vals.sort()
            n_drop = min(2, max(0, len(vals) - 2))
            pred = float(np.mean(vals[:len(vals) - n_drop]))
            preds[k] = float(np.clip(pred, 0, 180))
        else:
            # Simple average + bias correction
            pred = float(np.mean(vals)) - biases.get(k, 0.0)
            preds[k] = float(np.clip(pred, -180, 180))
    return preds

# --- train: learn bias from development LOO ---
def do_train():
    seq = json.loads(Path('seqarm-fold.json').read_text())
    limb = json.loads(Path('limb-fold.json').read_text())
    compact = json.loads(Path('compact-loo.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))
    print(f'LOO frames: {len(common)}', flush=True)

    # Geometry references for ALL dev subjects
    ref_angles = {}
    for path in sorted(Path('arms').glob('*.npz')):
        geom = Path('geometry') / (path.stem.rsplit('-', 1)[0] + '.npz')
        if not geom.exists(): continue
        arm = np.load(path); pts = np.load(geom)['points']
        n = min(len(arm['tracks']), len(pts))
        frames = arm['frames'][:n] if 'frames' in arm else np.arange(0, n * 4, 4)
        for side in (0, 1):
            y = ref_labels(pts[:n], side)
            for fi in range(n):
                fid = f"{path.stem}-{int(frames[fi])}"
                row = ref_angles.setdefault(fid, {})
                row[ANGLES[side]] = float(y[fi, 0])
                if side == 1: row[ANGLES[2]] = float(y[fi, 1])
    print(f'Reference frames: {len(ref_angles)}', flush=True)

    # Compute xcam predictions and signed errors per angle
    signed_errors = {k: [] for k in ANGLES}
    for fid in common:
        if fid not in ref_angles: continue
        ref = ref_angles[fid]
        other = xcam_pair(fid)
        for k in ANGLES:
            if k not in ref: continue
            vals = [val(seq[fid].get(k, [0])), val(limb[fid].get(k, [0])),
                    val(compact[fid].get(k, [0]))]
            if other in seq:
                vals.extend([val(seq[other].get(k, [0])), val(limb[other].get(k, [0])),
                             val(compact[other].get(k, [0]))])
            pred = float(np.mean(vals))
            err = ((pred - ref[k]) + 180) % 360 - 180
            signed_errors[k].append(err)

    biases = {}
    for k in ANGLES:
        errs = np.array(signed_errors[k])
        bias = float(np.mean(errs))
        abs_errs = np.abs(errs)
        p90_uncorr = np.sort(abs_errs)[math.ceil(0.9 * len(abs_errs)) - 1]
        abs_corr = np.abs(errs - bias)
        p90_corr = np.sort(abs_corr)[math.ceil(0.9 * len(abs_corr)) - 1]
        biases[k] = bias
        print(f'{k}: bias={bias:+.3f} LOO P90 uncorrected={p90_uncorr:.2f} corrected={p90_corr:.2f}',
              flush=True)

    # For elbows, bias correction isn't used (trimmed mean handles it)
    # For rightUpper, the bias is the key correction
    # Save only rightUpper bias (elbows use trimmed fusion, no bias needed)
    result = {k: float(biases[k]) for k in ANGLES}
    Path('xcam-biases.json').write_text(json.dumps(result))
    print(f'Saved biases: {result}', flush=True)


def do_predict(mode):
    """Generate fused predictions using xcam averaging."""
    seq = json.loads(Path(f'seqarm-{mode}.json').read_text())
    limb = json.loads(Path(f'limb-{mode}.json').read_text())
    compact = json.loads(Path(f'compact-{mode}.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))
    biases = json.loads(Path('xcam-biases.json').read_text())

    result = {}
    for fid in common:
        result[fid] = fuse_frame(fid, seq, limb, compact, biases)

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

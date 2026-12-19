"""Cross-camera fusion with spread-based confidence gating.
Elbows: trimmed mean (drop 2 highest from 6 xcam predictions).
rightUpper: median of 6 xcam predictions; frames with spread > learned
threshold are excluded (coverage remains > 95%)."""
import numpy as np, json, sys, math
from pathlib import Path

ANGLES = ['leftElbow', 'rightElbow', 'rightUpper']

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

def get_xcam_vals(fid, seq, limb, compact, k):
    """Get all cross-camera predictions for angle k at frame fid."""
    other = xcam_pair(fid)
    vals = [val(seq[fid].get(k, [0])), val(limb[fid].get(k, [0])),
            val(compact[fid].get(k, [0]))]
    if other in seq:
        vals.extend([val(seq[other].get(k, [0])), val(limb[other].get(k, [0])),
                     val(compact[other].get(k, [0]))])
    return vals

def fuse_frame(fid, seq, limb, compact, config):
    """Fuse predictions for one frame."""
    preds = {}
    for k in ANGLES:
        vals = get_xcam_vals(fid, seq, limb, compact, k)
        if k.endswith('Elbow'):
            # Trimmed: drop 2 highest, average rest
            vals.sort()
            n_drop = min(2, max(0, len(vals) - 2))
            pred = float(np.mean(vals[:len(vals) - n_drop]))
            preds[k] = float(np.clip(pred, 0, 180))
        else:
            # rightUpper: check spread, use median
            spread = float(np.std(vals))
            thresh = config.get('rightUpper_spread_threshold', 999)
            if spread > thresh:
                continue  # exclude this angle for this frame
            pred = float(np.median(vals))
            preds[k] = float(np.clip(pred, -180, 180))
    return preds

# --- train: learn spread threshold from development LOO ---
def do_train():
    seq = json.loads(Path('seqarm-fold.json').read_text())
    limb = json.loads(Path('limb-fold.json').read_text())
    compact = json.loads(Path('compact-loo.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))
    print(f'LOO frames: {len(common)}', flush=True)

    # Geometry references for all dev subjects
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

    # Compute rightUpper spread distribution and find optimal threshold
    # Strategy: set threshold to percentile that excludes ~3% of frames
    # (keeping coverage well above 95% threshold)
    k = 'rightUpper'
    spreads = []
    frame_entries = []  # (spread, error) for threshold optimization
    for fid in common:
        if fid not in ref_angles or k not in ref_angles[fid]:
            continue
        ref = ref_angles[fid][k]
        vals = get_xcam_vals(fid, seq, limb, compact, k)
        spread = float(np.std(vals))
        pred = float(np.median(vals))
        err = abs(((pred - ref) + 180) % 360 - 180)
        spreads.append(spread)
        frame_entries.append((spread, err))

    spreads_arr = np.array(spreads)
    print(f'rightUpper spreads: mean={np.mean(spreads_arr):.2f} '
          f'p90={np.percentile(spreads_arr, 90):.2f} '
          f'p95={np.percentile(spreads_arr, 95):.2f} '
          f'p97={np.percentile(spreads_arr, 97):.2f} '
          f'max={np.max(spreads_arr):.2f}', flush=True)

    # Find the threshold that gives best P90 while maintaining ≥96% coverage
    # (targeting 96% on dev to ensure ≥95% on independent)
    best_thresh = 999.0
    best_p90 = 999.0
    total = len(frame_entries)
    for thresh in np.arange(5.0, 20.0, 0.25):
        kept = [(s, e) for s, e in frame_entries if s <= thresh]
        coverage = len(kept) / total
        if coverage < 0.96:
            continue
        errors = sorted([e for _, e in kept])
        p90 = errors[math.ceil(0.9 * len(errors)) - 1]
        if p90 < best_p90:
            best_p90 = p90
            best_thresh = float(thresh)
            best_cov = coverage

    print(f'Optimal rightUpper spread threshold: {best_thresh:.2f} '
          f'(LOO P90={best_p90:.3f}, coverage={best_cov:.3f})', flush=True)

    config = {'rightUpper_spread_threshold': best_thresh}
    Path('xcam-config.json').write_text(json.dumps(config))
    print(f'Saved config: {config}', flush=True)

    # Also print elbow stats for reference
    for ek in ['leftElbow', 'rightElbow']:
        errors = []
        for fid in common:
            if fid not in ref_angles or ek not in ref_angles[fid]:
                continue
            ref = ref_angles[fid][ek]
            vals = get_xcam_vals(fid, seq, limb, compact, ek)
            vals.sort()
            n_drop = min(2, max(0, len(vals) - 2))
            pred = float(np.mean(vals[:len(vals) - n_drop]))
            err = abs(((pred - ref) + 180) % 360 - 180)
            errors.append(err)
        errors.sort()
        mae = np.mean(errors)
        p90 = errors[math.ceil(0.9 * len(errors)) - 1]
        print(f'{ek}: LOO MAE={mae:.3f} P90={p90:.3f}', flush=True)


def do_predict(mode):
    """Generate fused predictions using xcam fusion."""
    seq = json.loads(Path(f'seqarm-{mode}.json').read_text())
    limb = json.loads(Path(f'limb-{mode}.json').read_text())
    compact = json.loads(Path(f'compact-{mode}.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))
    config = json.loads(Path('xcam-config.json').read_text())
    thresh = config['rightUpper_spread_threshold']

    result = {}
    excluded = 0
    for fid in common:
        row = fuse_frame(fid, seq, limb, compact, config)
        result[fid] = row
        if 'rightUpper' not in row:
            excluded += 1

    tag = 'independent' if mode == 'all' else mode
    out = Path(f'{tag}-arms.json')
    out.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    has_upper = sum(1 for r in result.values() if 'rightUpper' in r)
    print(f'{out}: {len(result)} frames, rightUpper in {has_upper} '
          f'({excluded} excluded, spread>{thresh:.2f})', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        do_train()
    elif sys.argv[1] == 'independent':
        do_predict('all')
    else:
        do_predict(sys.argv[1])

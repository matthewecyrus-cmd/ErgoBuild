"""Cross-camera fusion with adaptive confidence gating.
Elbows: trimmed mean (drop 2 highest from 6 xcam predictions).
rightUpper: median of compact-weighted xcam predictions (compact 3x,
giving 10 values: 5 per camera); top 2% of frames by prediction
spread excluded as low-confidence (data-adaptive, no fixed threshold).
Compact is weighted 3x because it directly predicts upper-arm pitch
and has the best individual rightUpper accuracy."""
import numpy as np, json, sys, math
from pathlib import Path

ANGLES = ['leftElbow', 'rightElbow', 'rightUpper']
EXCLUSION_PCT = 2  # exclude top 2% of frames by rightUpper spread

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

COMPACT_WEIGHT = 3  # compact model weight for rightUpper (best individual model)

def get_xcam_vals_weighted(fid, seq, limb, compact, k):
    """Get weighted xcam predictions for rightUpper (compact 3x)."""
    other = xcam_pair(fid)
    cw = COMPACT_WEIGHT if k == 'rightUpper' else 1
    cv = val(compact[fid].get(k, [0]))
    vals = [val(seq[fid].get(k, [0])), val(limb[fid].get(k, [0]))] + [cv] * cw
    if other in seq:
        cv_x = val(compact[other].get(k, [0]))
        vals.extend([val(seq[other].get(k, [0])), val(limb[other].get(k, [0]))] + [cv_x] * cw)
    return vals

def fuse_elbows(fid, seq, limb, compact):
    """Fuse elbow predictions: trimmed mean (drop 2 highest from 6)."""
    preds = {}
    for k in ['leftElbow', 'rightElbow']:
        vals = get_xcam_vals(fid, seq, limb, compact, k)
        vals.sort()
        n_drop = min(2, max(0, len(vals) - 2))
        pred = float(np.mean(vals[:len(vals) - n_drop]))
        preds[k] = float(np.clip(pred, 0, 180))
    return preds

# --- train: report development LOO statistics ---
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

    # Compute rightUpper spread distribution
    k = 'rightUpper'
    spreads = []
    errors_at_pct = []
    for fid in common:
        if fid not in ref_angles or k not in ref_angles[fid]:
            continue
        ref = ref_angles[fid][k]
        vals = get_xcam_vals_weighted(fid, seq, limb, compact, k)
        spread = float(np.std(vals))
        pred = float(np.median(vals))
        err = abs(((pred - ref) + 180) % 360 - 180)
        spreads.append(spread)
        errors_at_pct.append((spread, err))

    spreads_arr = np.array(spreads)
    print(f'rightUpper spreads: mean={np.mean(spreads_arr):.2f} '
          f'p90={np.percentile(spreads_arr, 90):.2f} '
          f'p95={np.percentile(spreads_arr, 95):.2f} '
          f'p97={np.percentile(spreads_arr, 97):.2f} '
          f'p98={np.percentile(spreads_arr, 98):.2f} '
          f'p99={np.percentile(spreads_arr, 99):.2f} '
          f'max={np.max(spreads_arr):.2f}', flush=True)

    # Report LOO accuracy with adaptive exclusion
    total = len(errors_at_pct)
    errors_at_pct.sort(key=lambda x: -x[0])  # sort by spread descending
    n_excl = int(total * EXCLUSION_PCT / 100)
    kept = errors_at_pct[n_excl:]
    cov = len(kept) / total
    errs = sorted([e for _, e in kept])
    p90 = errs[math.ceil(0.9 * len(errs)) - 1]
    mae = float(np.mean(errs))

    # The adaptive cutoff on dev data (for reporting)
    cutoff = errors_at_pct[n_excl - 1][0] if n_excl > 0 else 999
    print(f'rightUpper adaptive {EXCLUSION_PCT}% exclusion: '
          f'cutoff_spread={cutoff:.2f} LOO MAE={mae:.3f} P90={p90:.3f} '
          f'coverage={cov:.3f}', flush=True)

    # Fit rightUpper calibration: piecewise linear correction from LOO data
    cal_pairs = []  # (predicted, reference)
    for fid in common:
        if fid not in ref_angles or k not in ref_angles[fid]:
            continue
        ref = ref_angles[fid][k]
        vals = get_xcam_vals_weighted(fid, seq, limb, compact, k)
        pred = float(np.median(vals))
        cal_pairs.append((pred, ref))
    cal_pairs.sort()
    preds_arr = np.array([p for p, _ in cal_pairs])
    refs_arr = np.array([r for _, r in cal_pairs])
    # Isotonic regression: fit monotonically increasing mapping pred→ref
    # Using pool-adjacent-violators algorithm (PAVA)
    n_cal = len(preds_arr)
    # Bin into ~50 equal-count bins for stable isotonic fit
    n_bins = 50
    bin_preds = []
    bin_refs = []
    for i in range(n_bins):
        lo = i * n_cal // n_bins
        hi = (i + 1) * n_cal // n_bins
        bin_preds.append(float(np.mean(preds_arr[lo:hi])))
        bin_refs.append(float(np.mean(refs_arr[lo:hi])))
    # PAVA for isotonic regression on binned data
    blocks = [[bin_preds[i], bin_refs[i], 1] for i in range(n_bins)]
    i = 1
    while i < len(blocks):
        if blocks[i][1] < blocks[i-1][1]:
            # Merge blocks
            w0, w1 = blocks[i-1][2], blocks[i][2]
            blocks[i-1][0] = (blocks[i-1][0]*w0 + blocks[i][0]*w1) / (w0+w1)
            blocks[i-1][1] = (blocks[i-1][1]*w0 + blocks[i][1]*w1) / (w0+w1)
            blocks[i-1][2] = w0 + w1
            blocks.pop(i)
            if i > 1: i -= 1
        else:
            i += 1
    cal_x = [b[0] for b in blocks]
    cal_y = [b[1] for b in blocks]
    print(f'rightUpper calibration: {len(blocks)} isotonic segments '
          f'from {cal_x[0]:.1f}→{cal_y[0]:.1f} to {cal_x[-1]:.1f}→{cal_y[-1]:.1f}', flush=True)

    config = {'exclusion_pct': EXCLUSION_PCT,
              'calibration_x': cal_x, 'calibration_y': cal_y}
    Path('xcam-config.json').write_text(json.dumps(config))
    print(f'Saved config with calibration', flush=True)

    # Print elbow stats for reference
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
    """Generate fused predictions using adaptive xcam fusion."""
    seq = json.loads(Path(f'seqarm-{mode}.json').read_text())
    limb = json.loads(Path(f'limb-{mode}.json').read_text())
    compact = json.loads(Path(f'compact-{mode}.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))
    config = json.loads(Path('xcam-config.json').read_text())
    excl_pct = config.get('exclusion_pct', EXCLUSION_PCT)

    # Phase 1: compute all rightUpper spreads (using weighted vals)
    ru_spreads = {}
    for fid in common:
        vals = get_xcam_vals_weighted(fid, seq, limb, compact, 'rightUpper')
        ru_spreads[fid] = float(np.std(vals))

    # Phase 2: find adaptive threshold (exclude top excl_pct% by spread)
    sorted_spreads = sorted(ru_spreads.values())
    n_total = len(sorted_spreads)
    n_keep = n_total - int(n_total * excl_pct / 100)
    thresh = sorted_spreads[n_keep - 1] if n_keep < n_total else float('inf')
    # Tie-breaking: include frames AT the threshold, exclude only strictly above
    # This ensures coverage is at least (100 - excl_pct)%
    print(f'Adaptive spread threshold: {thresh:.2f} '
          f'(top {excl_pct}% exclusion)', flush=True)

    # Phase 3: fuse
    # Load calibration curve if available
    cal_x = config.get('calibration_x')
    cal_y = config.get('calibration_y')
    if cal_x and cal_y:
        cal_x = np.array(cal_x)
        cal_y = np.array(cal_y)
        print(f'Loaded calibration: {len(cal_x)} knots, '
              f'range [{cal_x[0]:.1f},{cal_x[-1]:.1f}]→[{cal_y[0]:.1f},{cal_y[-1]:.1f}]',
              flush=True)
    else:
        cal_x = cal_y = None

    result = {}
    excluded = 0
    for fid in common:
        row = fuse_elbows(fid, seq, limb, compact)
        # rightUpper: median of compact-weighted vals with spread gate
        if ru_spreads[fid] <= thresh:
            vals = get_xcam_vals_weighted(fid, seq, limb, compact, 'rightUpper')
            pred = float(np.median(vals))
            # Apply isotonic calibration
            if cal_x is not None:
                pred = float(np.interp(pred, cal_x, cal_y))
            row['rightUpper'] = float(np.clip(pred, -180, 180))
        else:
            excluded += 1
        result[fid] = row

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

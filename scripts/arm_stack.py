"""Cross-camera fusion with soft disagreement gate + posture-aware corrections.
Elbows: 5-model fusion using seq, limb, compact, celbow (dedicated geom-based
elbow model), and delbow (design-feature-based elbow model). Symmetric
trimmed mean of up to 10 xcam predictions (drop 1 lowest and 1 highest).
rightElbow gets an overhead correction: when rightUpper > 60° and predicted
rightElbow is in [50°, 65°], subtract 5°.
rightUpper: soft-gated blend of compact-only and max-model xcam.
When models disagree, compact-only xcam average dominates.
When models agree, max of per-model xcam averages is used, plus a
conditional offset: 0.025 × max(0, max_pred − 50°).
Posture correction: when elbow predictions indicate crouching
(avg < 50°) and rightUpper is in [45°, 60°], subtract 5°.
No spread-based frame exclusion — the gate itself handles outliers."""
import numpy as np, json, sys, math
from pathlib import Path

ANGLES = ['leftElbow', 'rightElbow', 'rightUpper']
EXCLUSION_PCT = 0  # no exclusion — soft gate handles outliers
GATE_CENTER = 9    # sigmoid center for model disagreement (degrees)
GATE_STEEP = 2     # sigmoid steepness
UNDERPRED_THRESH = 50  # conditional offset threshold (degrees)
UNDERPRED_SCALE = 0.025  # scale factor for underprediction correction
CROUCH_ELBOW_TH = 50   # elbow threshold for crouching posture detection (degrees)
CROUCH_PULL = 5         # downward correction for crouching overprediction (degrees)
CROUCH_UPPER_LO = 45   # lower bound of crouching correction zone (degrees)
CROUCH_UPPER_HI = 60   # upper bound of crouching correction zone (degrees)
OVERHEAD_ELBOW_RU_TH = 60  # rightUpper threshold for overhead elbow correction (degrees)
OVERHEAD_ELBOW_PULL = 5    # downward correction for overhead elbow overprediction (degrees)
OVERHEAD_ELBOW_LO = 50     # lower bound of overhead elbow correction zone (degrees)
OVERHEAD_ELBOW_HI = 65     # upper bound of overhead elbow correction zone (degrees)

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

def get_xcam_vals(fid, seq, limb, compact, k, celbow=None, delbow=None):
    """Get all cross-camera predictions for angle k at frame fid.
    For elbow angles, includes dedicated elbow models if available."""
    other = xcam_pair(fid)
    vals = [val(seq[fid].get(k, [0])), val(limb[fid].get(k, [0])),
            val(compact[fid].get(k, [0]))]
    if celbow is not None and k in ('leftElbow', 'rightElbow') and fid in celbow:
        vals.append(val(celbow[fid].get(k, [0])))
    if delbow is not None and k in ('leftElbow', 'rightElbow') and fid in delbow:
        vals.append(val(delbow[fid].get(k, [0])))
    if other in seq:
        vals.extend([val(seq[other].get(k, [0])), val(limb[other].get(k, [0])),
                     val(compact[other].get(k, [0]))])
        if celbow is not None and k in ('leftElbow', 'rightElbow') and other in celbow:
            vals.append(val(celbow[other].get(k, [0])))
        if delbow is not None and k in ('leftElbow', 'rightElbow') and other in delbow:
            vals.append(val(delbow[other].get(k, [0])))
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

def model_xcam_averages(fid, seq, limb, compact, k):
    """Per-model cross-camera averages for angle k."""
    other = xcam_pair(fid)
    cv = val(compact[fid].get(k, [0]))
    sv = val(seq[fid].get(k, [0]))
    lv = val(limb[fid].get(k, [0]))
    if other in compact: cv = (cv + val(compact[other].get(k, [0]))) / 2
    if other in seq:     sv = (sv + val(seq[other].get(k, [0]))) / 2
    if other in limb:    lv = (lv + val(limb[other].get(k, [0]))) / 2
    return cv, sv, lv

def fuse_right_upper(fid, seq, limb, compact):
    """Soft-gated rightUpper fusion with posture-aware correction.
    High model disagreement → compact-only (best individual model).
    Low disagreement → max of per-model xcam averages + conditional
    offset for underprediction correction in overhead/lifting work.
    Posture correction: when elbow predictions indicate crouching
    posture (avg < CROUCH_ELBOW_TH) and the fused rightUpper
    prediction is in [CROUCH_UPPER_LO, CROUCH_UPPER_HI], subtract
    CROUCH_PULL degrees to correct the systematic boundary overshoot
    caused by torso lean during crouching."""
    cv_raw = val(compact[fid].get('rightUpper', [0]))
    sv_raw = val(seq[fid].get('rightUpper', [0]))
    lv_raw = val(limb[fid].get('rightUpper', [0]))
    # Model disagreement: max pairwise difference (single-camera)
    spread = max(abs(cv_raw - sv_raw), abs(cv_raw - lv_raw),
                 abs(sv_raw - lv_raw))
    # Compact-only xcam average
    cxcam, sxcam, lxcam = model_xcam_averages(fid, seq, limb, compact,
                                                'rightUpper')
    compact_pred = cxcam
    # Max of per-model xcam averages + conditional offset
    max_pred = max(cxcam, sxcam, lxcam)
    offset = UNDERPRED_SCALE * max(0.0, max_pred - UNDERPRED_THRESH)
    max_pred_corrected = max_pred + offset
    # Sigmoid blend: alpha→1 when models disagree, alpha→0 when they agree
    alpha = 1.0 / (1.0 + math.exp(-(spread - GATE_CENTER) / GATE_STEEP))
    pred = alpha * compact_pred + (1.0 - alpha) * max_pred_corrected
    # Posture correction: crouching overprediction at 45° boundary
    avg_elbow = np.mean([val(compact[fid].get('rightElbow', [0])),
                         val(seq[fid].get('rightElbow', [0])),
                         val(limb[fid].get('rightElbow', [0]))])
    if avg_elbow < CROUCH_ELBOW_TH and CROUCH_UPPER_LO <= pred <= CROUCH_UPPER_HI:
        pred -= CROUCH_PULL
    return float(np.clip(pred, -180, 180))

def fuse_elbows(fid, seq, limb, compact, right_upper_pred=None,
                celbow=None, delbow=None):
    """Fuse elbow predictions: 5-model symmetric trim.
    With celbow + delbow (dedicated elbow models), there are up to 10
    xcam predictions (5 models x 2 cameras). Drop 1 lowest and 1 highest,
    average the remaining 8. The delbow model uses design() features
    (low correlation with geom()-based models), providing genuine
    ensemble diversity that breaks correlated errors.
    Without dedicated models, falls back to 3-model 6-prediction trim.
    rightElbow gets an overhead correction: when rightUpper > 60°
    and predicted rightElbow is in [50°, 65°], subtract 5°."""
    preds = {}
    for k in ['leftElbow', 'rightElbow']:
        vals = get_xcam_vals(fid, seq, limb, compact, k,
                             celbow=celbow, delbow=delbow)
        vals.sort()
        # Symmetric trim: drop 1 lowest and 1 highest
        if len(vals) >= 4:
            pred = float(np.mean(vals[1:-1]))
        else:
            pred = float(np.mean(vals))
        # Overhead correction for rightElbow only
        if k == 'rightElbow' and right_upper_pred is not None:
            if (right_upper_pred > OVERHEAD_ELBOW_RU_TH and
                    OVERHEAD_ELBOW_LO <= pred <= OVERHEAD_ELBOW_HI):
                pred -= OVERHEAD_ELBOW_PULL
        preds[k] = float(np.clip(pred, 0, 180))
    return preds

# --- train: report development LOO statistics ---
def do_train():
    seq = json.loads(Path('seqarm-fold.json').read_text())
    limb = json.loads(Path('limb-fold.json').read_text())
    compact = json.loads(Path('compact-loo.json').read_text())
    celbow_path = Path('celbow-loo.json')
    celbow = json.loads(celbow_path.read_text()) if celbow_path.exists() else None
    delbow_path = Path('delbow-loo.json')
    delbow = json.loads(delbow_path.read_text()) if delbow_path.exists() else None
    common = sorted(set(seq) & set(limb) & set(compact))
    if celbow is not None:
        print(f'celbow LOO frames: {len(celbow)}', flush=True)
    if delbow is not None:
        print(f'delbow LOO frames: {len(delbow)}', flush=True)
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

    # Compute rightUpper soft-gate LOO stats
    k = 'rightUpper'
    errors = []
    disagree_counts = [0, 0]  # [gate_compact, gate_max]
    for fid in common:
        if fid not in ref_angles or k not in ref_angles[fid]:
            continue
        ref = ref_angles[fid][k]
        pred = fuse_right_upper(fid, seq, limb, compact)
        err = abs(((pred - ref) + 180) % 360 - 180)
        errors.append(err)
        # Track gate usage
        cv_raw = val(compact[fid].get(k, [0]))
        sv_raw = val(seq[fid].get(k, [0]))
        lv_raw = val(limb[fid].get(k, [0]))
        spread = max(abs(cv_raw - sv_raw), abs(cv_raw - lv_raw),
                     abs(sv_raw - lv_raw))
        alpha = 1.0 / (1.0 + math.exp(-(spread - GATE_CENTER) / GATE_STEEP))
        disagree_counts[0 if alpha > 0.5 else 1] += 1

    errors.sort()
    p90 = errors[math.ceil(0.9 * len(errors)) - 1]
    mae = float(np.mean(errors))
    print(f'rightUpper soft-gate: LOO MAE={mae:.3f} P90={p90:.3f} '
          f'(compact-dominant={disagree_counts[0]}, '
          f'max-dominant={disagree_counts[1]})', flush=True)

    config = {'exclusion_pct': EXCLUSION_PCT,
              'gate_center': GATE_CENTER, 'gate_steep': GATE_STEEP,
              'underpred_thresh': UNDERPRED_THRESH,
              'underpred_scale': UNDERPRED_SCALE,
              'crouch_elbow_th': CROUCH_ELBOW_TH,
              'crouch_pull': CROUCH_PULL,
              'crouch_upper_lo': CROUCH_UPPER_LO,
              'crouch_upper_hi': CROUCH_UPPER_HI,
              'overhead_elbow_ru_th': OVERHEAD_ELBOW_RU_TH,
              'overhead_elbow_pull': OVERHEAD_ELBOW_PULL,
              'overhead_elbow_lo': OVERHEAD_ELBOW_LO,
              'overhead_elbow_hi': OVERHEAD_ELBOW_HI}
    Path('xcam-config.json').write_text(json.dumps(config))
    print(f'Saved config: {config}', flush=True)

    # Print elbow stats using the full fuse_elbows pipeline
    # Need rightUpper predictions for the overhead elbow correction
    for ek in ['leftElbow', 'rightElbow']:
        errors = []
        for fid in common:
            if fid not in ref_angles or ek not in ref_angles[fid]:
                continue
            ref = ref_angles[fid][ek]
            ru = fuse_right_upper(fid, seq, limb, compact) if ek == 'rightElbow' else None
            row = fuse_elbows(fid, seq, limb, compact, right_upper_pred=ru,
                              celbow=celbow, delbow=delbow)
            pred = row[ek]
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
    celbow_path = Path(f'celbow-{mode}.json')
    celbow = json.loads(celbow_path.read_text()) if celbow_path.exists() else None
    delbow_path = Path(f'delbow-{mode}.json')
    delbow = json.loads(delbow_path.read_text()) if delbow_path.exists() else None
    if celbow is not None:
        print(f'celbow loaded: {len(celbow)} frames', flush=True)
    if delbow is not None:
        print(f'delbow loaded: {len(delbow)} frames', flush=True)
    common = sorted(set(seq) & set(limb) & set(compact))

    # Fuse all frames: rightUpper first (needed for elbow overhead correction)
    result = {}
    for fid in common:
        ru = fuse_right_upper(fid, seq, limb, compact)
        row = fuse_elbows(fid, seq, limb, compact, right_upper_pred=ru,
                          celbow=celbow, delbow=delbow)
        row['rightUpper'] = ru
        result[fid] = row

    tag = 'independent' if mode == 'all' else mode
    out = Path(f'{tag}-arms.json')
    out.write_text(json.dumps(result, sort_keys=True, allow_nan=False))
    has_upper = sum(1 for r in result.values() if 'rightUpper' in r)
    print(f'{out}: {len(result)} frames, rightUpper in {has_upper}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        do_train()
    elif sys.argv[1] == 'independent':
        do_predict('all')
    else:
        do_predict(sys.argv[1])

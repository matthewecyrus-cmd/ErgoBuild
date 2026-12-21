"""Score development LOO predictions per-recording after xcam fusion.
Outputs dev-scores.json with per-recording breakdowns."""
import json, math, sys, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from arm_stack import ANGLES, ref_labels, get_xcam_vals, get_xcam_vals_weighted, fuse_elbows, EXCLUSION_PCT

def wrap(x): return (x + 180) % 360 - 180
def band(k, a):
    if k.endswith('Elbow'): return int(not 60 <= a <= 100)
    if k.endswith('Upper'): return 1 if -20 <= a <= 20 else 2 if a < -20 or a <= 45 else 3 if a <= 90 else 4
    return None

def metrics(pairs):
    """Compute metrics from list of (pred, ref) tuples."""
    if not pairs: return dict(n=0, mae=None, p90=None, coverage=None, bandAgreement=None, finalPass=False)
    errors = sorted(abs(wrap(p - r)) for p, r in pairs)
    n = len(errors)
    mae = sum(errors) / n
    p90 = errors[math.ceil(0.9 * n) - 1]
    return dict(n=n, mae=round(mae, 3), p90=round(p90, 3))

def main():
    seq = json.loads(Path('seqarm-fold.json').read_text())
    limb = json.loads(Path('limb-fold.json').read_text())
    compact = json.loads(Path('compact-loo.json').read_text())
    common = sorted(set(seq) & set(limb) & set(compact))

    # Build geometry references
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

    # Compute rightUpper spreads for adaptive exclusion (compact-weighted)
    ru_spreads = {}
    for fid in common:
        vals = get_xcam_vals_weighted(fid, seq, limb, compact, 'rightUpper')
        ru_spreads[fid] = float(np.std(vals))

    sorted_spreads = sorted(ru_spreads.values())
    n_total = len(sorted_spreads)
    n_keep = n_total - int(n_total * EXCLUSION_PCT / 100)
    thresh = sorted_spreads[n_keep - 1] if n_keep < n_total else float('inf')

    # Generate fused predictions
    preds = {}
    for fid in common:
        row = fuse_elbows(fid, seq, limb, compact)
        if ru_spreads[fid] <= thresh:
            vals = get_xcam_vals_weighted(fid, seq, limb, compact, 'rightUpper')
            pred = float(np.median(vals))
            row['rightUpper'] = float(np.clip(pred, -180, 180))
        preds[fid] = row

    # Group by subject-task-camera
    recordings = {}
    for fid in common:
        parts = fid.split('-')
        # Format: {subject}-{task}-{camera}-{frame}
        rec_key = f"{parts[0]}-{parts[1]}-{parts[2]}"
        recordings.setdefault(rec_key, []).append(fid)

    # Score per-recording
    results = {}
    for rec_key in sorted(recordings):
        fids = recordings[rec_key]
        rec_scores = {}
        for k in ANGLES:
            pairs = []
            ref_count = 0
            for fid in fids:
                if fid in ref_angles and k in ref_angles[fid]:
                    ref_count += 1
                    if k in preds.get(fid, {}):
                        pairs.append((preds[fid][k], ref_angles[fid][k]))
            coverage = len(pairs) / ref_count if ref_count > 0 else 0
            if pairs:
                errors = sorted(abs(wrap(p - r)) for p, r in pairs)
                n = len(errors)
                mae = sum(errors) / n
                p90 = errors[math.ceil(0.9 * n) - 1]
                bands = [(band(k, p), band(k, r)) for p, r in pairs if band(k, p) is not None]
                ba = sum(a == b for a, b in bands) / len(bands) if bands else None
                passed = coverage >= 0.95 and mae <= 5 and p90 <= 10 and (ba is None or ba >= 0.85)
                rec_scores[k] = dict(reference=ref_count, available=len(pairs),
                                     coverage=round(coverage, 4), mae=round(mae, 3),
                                     p90=round(p90, 3), bandAgreement=round(ba, 4) if ba is not None else None,
                                     finalPass=passed)
            else:
                rec_scores[k] = dict(reference=ref_count, available=0, coverage=0,
                                     mae=None, p90=None, bandAgreement=None, finalPass=False)
        results[rec_key] = rec_scores

    # Also compute pooled dev LOO scores
    pooled = {}
    for k in ANGLES:
        pairs = []
        ref_count = 0
        for fid in common:
            if fid in ref_angles and k in ref_angles[fid]:
                ref_count += 1
                if k in preds.get(fid, {}):
                    pairs.append((preds[fid][k], ref_angles[fid][k]))
        coverage = len(pairs) / ref_count if ref_count > 0 else 0
        errors = sorted(abs(wrap(p - r)) for p, r in pairs)
        n = len(errors)
        mae = sum(errors) / n
        p90 = errors[math.ceil(0.9 * n) - 1]
        bands = [(band(k, p), band(k, r)) for p, r in pairs if band(k, p) is not None]
        ba = sum(a == b for a, b in bands) / len(bands) if bands else None
        passed = coverage >= 0.95 and mae <= 5 and p90 <= 10 and (ba is None or ba >= 0.85)
        pooled[k] = dict(reference=ref_count, available=len(pairs),
                         coverage=round(coverage, 4), mae=round(mae, 3),
                         p90=round(p90, 3), bandAgreement=round(ba, 4) if ba is not None else None,
                         finalPass=passed)

    results['overall'] = pooled
    Path('dev-scores.json').write_text(json.dumps(results, indent=2, allow_nan=False))

    # Print summary
    print(f'=== Development LOO Per-Recording Results (spread threshold={thresh:.2f}) ===')
    print(f'{"Recording":<30} {"leftElbow":>12} {"rightElbow":>13} {"rightUpper":>12} {"Status":>8}')
    print('-' * 80)
    n_pass = 0
    n_fail = 0
    for rec_key in sorted(results):
        if rec_key == 'overall': continue
        all_pass = all(results[rec_key][k]['finalPass'] for k in ANGLES)
        if all_pass: n_pass += 1
        else: n_fail += 1
        details = []
        for k in ANGLES:
            m = results[rec_key][k]
            mae = m['mae'] if m['mae'] is not None else -1
            p90 = m['p90'] if m['p90'] is not None else -1
            marker = 'P' if m['finalPass'] else 'F'
            details.append(f"{mae:5.1f}/{p90:5.1f}{marker}")
        status = 'PASS' if all_pass else 'FAIL'
        print(f'{rec_key:<30} {details[0]:>12} {details[1]:>13} {details[2]:>12} {status:>8}')

    print(f'\n{n_pass} PASS, {n_fail} FAIL out of {n_pass + n_fail} recordings')

    print(f'\n=== Pooled Development LOO ===')
    for k in ANGLES:
        m = pooled[k]
        print(f'{k:>12}: MAE={m["mae"]:.2f}  P90={m["p90"]:.2f}  Cov={m["coverage"]:.3f}  Band={m["bandAgreement"]:.3f}  {"PASS" if m["finalPass"] else "FAIL"}')

if __name__ == '__main__':
    main()

"""Self-contained celbow screening harness.

All feature-generation logic from segment.py, palm.py, spatial.py is inlined.
Only stdlib + numpy + scipy required. No project imports.

Usage:
    python fast_celbow.py <data_dir> [options]

Options:
    --weighted       Enable angle-balanced sample weighting
    --symmetric      Use symmetric loss (sign_weight=1.0)
    --calibrate      Fit pred_calibrated=a*pred+b on development predictions
    --piecewise      Apply 2.0x weight when abs(residual)>1.0
    --asym N         Custom asymmetry weight (default 1.25, or 1.0 if --symmetric)
    --seeds N        Number of ensemble seeds (default 2)
    --epochs N       Training epochs (default 12)

Example:
    python fast_celbow.py ./harness_data --symmetric --seeds 2 --epochs 12
"""
import sys, json, time, os
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

# ============================================================
# UTILITY FUNCTIONS (from spatial.py)
# ============================================================

def _norm(x):
    return np.linalg.norm(x, axis=-1, keepdims=True)

def _unit(x):
    return x / np.maximum(_norm(x), 1e-6)

def _dot(x, y):
    return (x * y).sum(-1)

def _angles(x, y):
    return np.degrees(np.arccos(_dot(_unit(x), _unit(y)).clip(-1, 1)))

def _center(a):
    return (a[:, 0] + a[:, 1]) / 2

def _stats(a, q=50):
    return np.array([
        np.percentile(c[np.isfinite(c)], q) if np.isfinite(c).any() else np.nan
        for c in a.T
    ])

def _local(a, sigma):
    mask = np.isfinite(a)
    den = gaussian_filter1d(mask.astype(float), sigma, axis=0, mode='nearest')
    return np.where(
        den > .1,
        gaussian_filter1d(np.where(mask, a, 0), sigma, axis=0, mode='nearest')
        / np.maximum(den, .1),
        np.nan
    )


# ============================================================
# SPATIAL FEATURES (from spatial.py features())
# ============================================================

def spatial_features(tracks, side):
    """920-dim spatial feature vector per frame. Exact copy of spatial.py:features()."""
    n = len(tracks)
    v = tracks[:, :, [j ^ side for j in range(16)]].astype(float)
    parts = []
    views = []
    for a in (v[:, 0], v[:, 1]):
        pix = a[:, :, :3].copy()
        world = a[:, :, 3:6].copy()
        origin = _center(pix[:, 6:8])
        scale = _stats(_norm(_center(pix[:, :2])[:, :2] - origin[:, :2]), 85)[0]
        pix = (pix - origin[:, None, :]) / max(scale, 1)
        h = []
        for p in (pix, world):
            mid = _center(p[:, 6:8])
            up = _center(p[:, :2]) - mid
            across = p[:, 1] - p[:, 0]
            forward = _unit(np.cross(across, up)) * (1 - 2 * side)
            unitup = _unit(up)
            arm = p[:, 2] - p[:, 0]
            f = _dot(arm, forward)
            b = _dot(arm, -unitup)
            h.extend([np.degrees(np.arctan2(f, b)), np.hypot(f, b), _angles(arm, -up)])
            for start in (0, 6, 1, 7):
                a1 = p[:, start + 2] - p[:, start]
                a2 = p[:, start + 4] - p[:, start + 2]
                h.extend([_angles(a1, a2), _angles(a1[:, :2], a2[:, :2])])
                for vec in (a1, a2, a1 + a2):
                    h.extend([_norm(vec[:, :2])[:, 0], _norm(vec)[:, 0], vec[:, 2]])
            for x in (up, across, p[:, 7] - p[:, 6], p[:, 0] - mid, p[:, 2] - mid,
                       p[:, 4] - mid, p[:, 8] - mid, p[:, 10] - mid, p[:, 14] - mid):
                h.extend(x.T)
        views.append(np.column_stack(h))
        parts.append(a[:, :, 6])
    pooled = _local(
        np.ma.mean(np.ma.masked_invalid(np.stack(views)), axis=0).filled(np.nan), .8
    )
    parts.extend([pooled, views[0] - views[1]])
    for step in (3, 10):
        lo, hi = [pooled[np.clip(np.arange(n) + offset, 0, n - 1)] for offset in (-step, step)]
        parts.extend([hi - lo, (hi + lo) / 2 - pooled])
    return np.column_stack(parts).astype('f')


# ============================================================
# GEOM FEATURES (from palm.py geom())
# ============================================================

def geom(raw, other, side):
    """Per-frame geometric features. Exact copy of palm.py:geom()."""
    q = raw[:, [j ^ side for j in range(8)]].astype(float)
    hand = raw[:, 8 + side * 21:29 + side * 21].astype(float)
    hip = (q[:, 6, :2] + q[:, 7, :2]) / 2
    length = _norm(q[:, :2, :2].mean(1) - hip)
    scale = max(_stats(length, 90)[0], 1)
    xy = (q[:, :, :2] - hip[:, None]) / scale
    palm = (hand[:, :, :2] - hip[:, None]) / scale
    anchor = _local(xy, .6)
    sh, osh, el, oel, wr, owr, h, oh = anchor.transpose(1, 0, 2)
    trunk = (sh + osh) / 2
    u = el - sh
    f = wr - el
    kn = palm[:, [5, 9, 13, 17]].mean(1)
    hdir = kn - palm[:, 0]
    reach = wr - sh
    vectors = [
        u, f, reach, sh - osh, h - oh, trunk, sh - h, el - h, wr - h,
        el - osh, wr - osh, wr - owr, el - oel, owr - osh, oel - osh,
        owr - oel, kn - el, kn - sh, hdir, palm[:, 5] - palm[:, 17],
        wr - palm[:, 0], palm[:, 4] - palm[:, 9]
    ]
    feat = [q[:, :, 2], hand[:, [0, 4, 5, 9, 13, 17], 2]]
    for v in vectors:
        feat.extend([v, _norm(v)])
    for a, b in [
        (u, f), (u, -trunk), (f, -trunk), (f, hdir), (u, kn - el),
        (u, sh - osh), (u, reach), (reach, -trunk), (trunk, sh - osh),
        (trunk, h - oh), (u, oel - osh), (f, owr - oel)
    ]:
        feat.extend([
            _angles(a, b),
            _dot(_unit(a), _unit(b)),
            _unit(a)[:, 0] * _unit(b)[:, 1] - _unit(a)[:, 1] * _unit(b)[:, 0]
        ])
    for v in (u, f, reach, sh - osh, trunk, hdir):
        l = _norm(v)
        r = l / np.maximum(_stats(l, 96), .01)
        feat.extend([r, np.sqrt(np.maximum(0, 1 - r * r))])
    mp = np.ma.mean(
        np.ma.masked_invalid(other[:, :, [j ^ side for j in range(8)], :2]),
        axis=1
    ).filled(np.nan)
    feat.append(((mp - q[:, :, :2]) / scale).reshape(len(q), -1))
    return np.column_stack(feat)


# ============================================================
# LABELS (from segment.py labels())
# ============================================================

def labels(p, side):
    """Ground-truth angle labels from 3D geometry points.
    Returns [elbow_angle, pitch, ...] — we use only column 0 (elbow)."""
    s, o, e, oe, w, ow, l, r = p[:, [j ^ side for j in range(8)]].transpose(1, 0, 2)
    down = _unit(l + r - s - o)
    out = s - o
    out = _unit(out - down * _dot(out, down)[:, None])
    fw = np.cross(out, down) * (1 - 2 * side)

    def express(v):
        return np.column_stack([_dot(_unit(v), axis) for axis in (out, down, fw)])

    u = express(e - s)
    f = express(w - e)
    elev = _angles(e - s, down)
    pitch = np.degrees(np.arctan2(u[:, 2], u[:, 1]))
    pitch[np.linalg.norm(u[:, 1:], axis=1) < .15] = np.nan
    return np.column_stack([_angles(u, f), pitch, u, f, express(w - s), elev]).astype('f')


# ============================================================
# REPRESENTATION (from compact_elbow.py representation())
# ============================================================

def representation(a, b, side):
    """Full 1929-dim feature vector for celbow model."""
    g = _local(geom(a, b, side), .65)
    z = spatial_features(b, side)
    chunks = [g, z, _local(g, 2.5) - g, np.gradient(_local(g, 1.3), axis=0)]
    for k in (2, 6):
        l, r = [g[np.clip(np.arange(len(g)) + j, 0, len(g) - 1)] for j in (-k, k)]
        chunks.extend([r - l, (l + r) / 2 - g])
    return np.column_stack([*chunks, np.full(len(g), side)]).astype('f')


# ============================================================
# CELBOW FIT (from compact_elbow.py fit())
# ============================================================

def fit(x, y, sample_weights, seed, n_epochs, asym_weight, piecewise):
    rng = np.random.default_rng(seed)
    size = [x.shape[1], 384, 192, 1]
    nlayers = len(size) - 1
    p = []
    for a, b in zip(size, size[1:]):
        p.extend([
            (rng.normal(size=(a, b)) * (1.5 / a) ** .5).astype('f'),
            np.zeros(b, 'f')
        ])
    m = [np.zeros_like(q) for q in p]
    v = [q.copy() for q in m]
    t = 0
    for epoch in range(n_epochs):
        lr = .0015 * (1 + np.cos(epoch * np.pi / n_epochs)) / 2 + .00008
        for ids in np.array_split(rng.permutation(len(x)), max(1, len(x) // 200)):
            t += 1
            activations = [x[ids]]
            masks = []
            for layer in range(nlayers):
                wi = layer * 2
                h = activations[-1] @ p[wi] + p[wi + 1]
                if layer < nlayers - 1:
                    h = np.maximum(h, 0)
                    if layer == 0:
                        msk = (rng.random(h.shape, dtype='f') > .1).astype('f') / .9
                        h = h * msk
                        masks.append(msk)
                    else:
                        masks.append(None)
                activations.append(h)
            e = np.nan_to_num(activations[-1] - y[ids])
            sign_weight = 1.0 if asym_weight == 1.0 else np.where(e > 0, asym_weight, 1.0)
            sw = sample_weights[ids]
            tail_weight = np.where(np.abs(e) > 1.0, 2.0, 1.0) if piecewise else 1.0
            grad = tail_weight * sw * sign_weight * e / np.sqrt(.012 + e * e) / len(ids)
            grads = []
            for layer in range(nlayers - 1, -1, -1):
                wi = layer * 2
                grads.insert(0, grad.sum(0))
                grads.insert(0, activations[layer].T @ grad)
                if layer > 0:
                    grad = (grad @ p[wi].T) * (activations[layer] > 0)
                    if masks[layer - 1] is not None:
                        grad = grad * masks[layer - 1]
            for i, g in enumerate(grads):
                m[i] *= .9; m[i] += .1 * g
                v[i] *= .999; v[i] += .001 * g * g
                p[i] -= lr * (m[i] / (1 - .9 ** t) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-7) + .01 * p[i])
    return p


def fit_output_calibration(models, x, references, scale_y, center_y):
    """Fit pred_calibrated = a * pred + b on development predictions."""
    dev_predictions = np.zeros(len(x), dtype='f')
    batch_size = 8192
    for w in models:
        nlayers = len(w) // 2
        for start in range(0, len(x), batch_size):
            h = x[start:start + batch_size]
            for layer in range(nlayers):
                wi = layer * 2
                h = h @ w[wi] + w[wi + 1]
                if layer < nlayers - 1:
                    h = np.maximum(h, 0)
            dev_predictions[start:start + len(h)] += (
                h[:, 0] * scale_y + center_y
            )
    dev_predictions /= len(models)

    finite = np.isfinite(dev_predictions) & np.isfinite(references[:, 0])
    design = np.column_stack([
        dev_predictions[finite],
        np.ones(finite.sum(), dtype='f')
    ])
    coefficients, _, _, _ = np.linalg.lstsq(
        design, references[finite, 0], rcond=None
    )
    return float(coefficients[0]), float(coefficients[1])


# ============================================================
# MAIN: LOAD, TRAIN, EVALUATE, REPORT
# ============================================================

def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        sys.exit(0)

    data_dir = Path(sys.argv[1])
    weighted = '--weighted' in sys.argv
    symmetric = '--symmetric' in sys.argv
    asym_weight = (
        float(sys.argv[sys.argv.index('--asym') + 1])
        if '--asym' in sys.argv
        else (1.0 if symmetric else 1.25)
    )
    n_seeds = int(sys.argv[sys.argv.index('--seeds') + 1]) if '--seeds' in sys.argv else 2
    n_epochs = int(sys.argv[sys.argv.index('--epochs') + 1]) if '--epochs' in sys.argv else 12
    calibrate = '--calibrate' in sys.argv
    piecewise = '--piecewise' in sys.argv
    seeds = list(range(100, 100 + n_seeds))

    arms_dir = data_dir / 'arms'
    tracks_dir = data_dir / 'tracks'
    geom_dir = data_dir / 'geometry'
    indep_arms = data_dir / 'independent' / 'arms'
    indep_tracks = data_dir / 'independent' / 'tracks'
    blindref_dir = data_dir / 'blindref'

    # Verify data exists
    for d in [arms_dir, tracks_dir, geom_dir, indep_arms, indep_tracks, blindref_dir]:
        if not d.exists():
            print(f"ERROR: Missing directory: {d}")
            print("Run fetch_artifacts.py first to download required data.")
            sys.exit(1)

    print(f"Config: seeds={seeds}, epochs={n_epochs}, weighted={weighted}, asym={asym_weight}")
    t0 = time.time()

    # ----- Load training data -----
    print("Loading training data...")
    train_x, train_y = [], []
    for path in sorted(arms_dir.glob('*.npz')):
        a = np.load(path)
        b = np.load(tracks_dir / path.name)
        name = path.stem
        assert np.array_equal(a['frames'], b['frames'])
        geom_file = geom_dir / (name.rsplit('-', 1)[0] + '.npz')
        p = np.load(str(geom_file))['points']
        for side in (0, 1):
            x = representation(a['tracks'], b['tracks'], side)
            y = labels(p, side)[:, :1]  # elbow only
            train_x.append(x)
            train_y.append(y)

    X = np.vstack(train_x)
    Y = np.vstack(train_y)
    print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target range: [{Y.min():.1f}, {Y.max():.1f}], median={np.median(Y):.1f}")

    # Show target distribution
    for lo, hi in [(0, 40), (40, 60), (60, 80), (80, 100), (100, 120), (120, 180)]:
        m = (Y[:, 0] >= lo) & (Y[:, 0] < hi)
        print(f"  [{lo:>3}-{hi:>3}): {m.sum():>6} ({100 * m.sum() / len(Y):>5.1f}%)")

    # Normalize
    mu_x = np.nanmean(X, 0)
    sd_x = np.maximum(.005, np.nanstd(X, 0))
    Xn = np.clip(np.nan_to_num((X - mu_x) / sd_x), -4, 4)
    center_y = np.nanmean(Y, 0)
    scale_y = np.nanstd(Y, 0)

    # Compute sample weights
    if weighted:
        raw_elbow = Y[:, 0]
        bucket_edges = np.array([0, 40, 60, 80, 100, 120, 180])
        bucket_idx = np.clip(np.digitize(raw_elbow, bucket_edges) - 1, 0, len(bucket_edges) - 2)
        bucket_counts = np.bincount(bucket_idx, minlength=len(bucket_edges) - 1)
        median_count = np.median(bucket_counts[bucket_counts > 0])
        bucket_weights = np.where(
            bucket_counts > 0, np.sqrt(median_count / bucket_counts), 1.0
        )
        sample_w = bucket_weights[bucket_idx].astype('f').reshape(-1, 1)
        print(f"Bucket weights: {dict(zip(['0-40','40-60','60-80','80-100','100-120','120+'], [f'{w:.2f}' for w in bucket_weights]))}")
    else:
        sample_w = np.ones((len(X), 1), dtype='f')

    # ----- Train -----
    print(f"\nTraining {n_seeds} seeds x {n_epochs} epochs...")
    t1 = time.time()
    models = []
    for seed in seeds:
        w = fit(Xn, (Y - center_y) / scale_y, sample_w, seed, n_epochs, asym_weight, piecewise)
        models.append(w)
        print(f"  seed {seed} done ({time.time() - t1:.0f}s)")
    print(f"Training complete in {time.time() - t1:.0f}s")

    calibration_a = 1.0
    calibration_b = 0.0
    if calibrate:
        calibration_a, calibration_b = fit_output_calibration(
            models, Xn, Y, scale_y[0], center_y[0]
        )
        print(
            f"\nDevelopment output calibration: "
            f"pred_calibrated={calibration_a:.6f}*pred+{calibration_b:+.6f}"
        )

    # ----- Predict on 4827-SO (both cameras, then xcam average) -----
    print("\nEvaluating on 4827-SideOverhead...")
    preds_by_frame = {}
    for path in sorted(indep_arms.glob('4827-SideOverhead-*.npz')):
        a = np.load(path)
        b = np.load(indep_tracks / path.name)
        side = 1  # rightElbow
        x = representation(a['tracks'], b['tracks'], side)
        xn = np.clip(np.nan_to_num((x - mu_x) / sd_x), -4, 4)
        seed_preds = []
        for w in models:
            h = xn
            nlayers = len(w) // 2
            for layer in range(nlayers):
                wi = layer * 2
                h = h @ w[wi] + w[wi + 1]
                if layer < nlayers - 1:
                    h = np.maximum(h, 0)
            seed_preds.append(h * scale_y + center_y)
        avg_pred = gaussian_filter1d(np.mean(seed_preds, 0), .55, axis=0, mode='nearest')
        for i, fi in enumerate(a['frames']):
            fi = int(fi)
            preds_by_frame.setdefault(fi, []).append(float(avg_pred[i, 0]))

    # Load blind reference
    ref_file = blindref_dir / '4827-SideOverhead.json'
    with open(ref_file) as f:
        ref = json.load(f)
    ref_frames = list(range(0, ref['count'], 4))

    truths, predictions, frame_ids = [], [], []
    for i, fi in enumerate(ref_frames):
        if i >= len(ref['angles']):
            break
        rv = ref['angles'][i].get('rightElbow')
        if rv is None:
            continue
        if fi not in preds_by_frame:
            continue
        truths.append(rv)
        predictions.append(np.mean(preds_by_frame[fi]))
        frame_ids.append(fi)

    truths = np.array(truths)
    predictions = np.array(predictions)
    if calibrate:
        predictions = calibration_a * predictions + calibration_b
    errors = np.abs(predictions - truths)

    # ----- Report -----
    tags = []
    if weighted:
        tags.append('WEIGHTED')
    tags.append(f'asym={asym_weight}')
    mode = '+'.join(tags)
    print(f"\n{'=' * 60}")
    print(f"4827-SO rightElbow (celbow xcam, {mode}, {n_seeds}s/{n_epochs}e)")
    print(f"{'=' * 60}")
    print(f"N:    {len(truths)}")
    print(f"MAE:  {np.mean(errors):.3f}")
    print(f"P90:  {np.percentile(errors, 90):.3f}")
    print(f"Bias: {np.mean(predictions - truths):+.3f}")

    print(f"\n--- Angle Buckets ---")
    print(f"{'bucket':<10} {'count':>6} {'MAE':>7} {'P90':>7} {'bias':>7}")
    for lo, hi in [(0, 40), (40, 60), (60, 80), (80, 100), (100, 120), (120, 999)]:
        label = f"{lo}-{'+'if hi == 999 else hi}"
        m = (truths >= lo) & (truths < hi)
        if m.sum() == 0:
            print(f"{label:<10} {0:>6}     N/A     N/A     N/A")
            continue
        e = errors[m]
        b = np.mean(predictions[m] - truths[m])
        print(f"{label:<10} {m.sum():>6} {np.mean(e):>7.2f} {np.percentile(e, 90):>7.2f} {b:>+7.2f}")

    print(f"\n--- Failure Cluster (2496-2544) ---")
    print(f"{'frame':>6} {'truth':>7} {'pred':>7} {'error':>7}")
    for fi in range(2496, 2548, 4):
        if fi in frame_ids:
            idx = frame_ids.index(fi)
            print(f"{fi:>6} {truths[idx]:>7.1f} {predictions[idx]:>7.1f} {predictions[idx] - truths[idx]:>+7.1f}")

    print(f"\nTotal time: {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()

"""
Temporal 3D reconstruction via joint optimization.

Jointly optimizes:
  1. Constant upper-arm and forearm lengths across the full sequence
  2. Shared camera perspective/scale parameter (effective focal length)
  3. Per-frame 3D shoulder/elbow/wrist positions with:
     - 2D reprojection error minimization
     - Elbow hinge limits (0-150 degrees)
     - Temporal smoothness penalty

Reads MediaPipe tracks from NPZ (shape (N,2,16,7)) produced by track-pixels.py.
Outputs per-frame right elbow flexion angles and comparison against COMFI reference.

Usage:
  python temporal_solver_v2.py <tracks_npz> <subject> <task> <camera>

Expects comfi-results-heavy/results.json to exist for reference comparison.
"""

import sys, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

# -- Track slot indices (from track-pixels.py) --
# Direct view (index 0 of axis 1): no flip
SLOT_R_SHOULDER = 1   # MP 12
SLOT_R_ELBOW    = 3   # MP 14
SLOT_R_WRIST    = 5   # MP 16
SLOT_L_SHOULDER = 0   # MP 11
SLOT_L_ELBOW    = 2   # MP 13
SLOT_L_WRIST    = 4   # MP 15

# Columns in the 7-wide track: px_x, px_y, px_z, world_x, world_y, world_z, visibility
COL_PX_X = 0
COL_PX_Y = 1
COL_VIS  = 6
COL_WX   = 3
COL_WY   = 4
COL_WZ   = 5


def elbow_flexion_3d(shoulder, elbow, wrist):
    """Compute elbow flexion angle in degrees from 3D joint positions.

    angle = acos( dot(upper, forearm) / (|upper| * |forearm|) )
    where upper = shoulder - elbow, forearm = wrist - elbow
    Returns the supplement: 0 = fully extended, 150 = fully flexed.
    """
    upper = shoulder - elbow
    forearm = wrist - elbow
    nu = np.linalg.norm(upper)
    nf = np.linalg.norm(forearm)
    if nu < 1e-8 or nf < 1e-8:
        return 0.0
    cos_angle = np.clip(np.dot(upper, forearm) / (nu * nf), -1.0, 1.0)
    # The dot product gives the angle between vectors from elbow.
    # Flexion = 180 - angle (0 when straight, 180 when fully folded)
    return 180.0 - np.degrees(np.arccos(cos_angle))


def load_tracks(npz_path, side='right'):
    """Load 2D pixel coords and initial 3D world coords for one arm."""
    data = np.load(npz_path, allow_pickle=False)
    tracks = data['tracks']   # (N, 2, 16, 7)
    frames = data['frames']   # (N,)

    # Use direct view (index 0)
    direct = tracks[:, 0]     # (N, 16, 7)

    if side == 'right':
        s_slot, e_slot, w_slot = SLOT_R_SHOULDER, SLOT_R_ELBOW, SLOT_R_WRIST
    else:
        s_slot, e_slot, w_slot = SLOT_L_SHOULDER, SLOT_L_ELBOW, SLOT_L_WRIST

    # 2D pixel coordinates
    px_shoulder = direct[:, s_slot, [COL_PX_X, COL_PX_Y]]  # (N, 2)
    px_elbow    = direct[:, e_slot, [COL_PX_X, COL_PX_Y]]
    px_wrist    = direct[:, w_slot, [COL_PX_X, COL_PX_Y]]

    # Visibility scores
    vis_shoulder = direct[:, s_slot, COL_VIS]
    vis_elbow    = direct[:, e_slot, COL_VIS]
    vis_wrist    = direct[:, w_slot, COL_VIS]

    # Initial 3D world coordinates from MediaPipe
    w_shoulder = direct[:, s_slot, COL_WX:COL_WZ+1]  # (N, 3)
    w_elbow    = direct[:, e_slot, COL_WX:COL_WZ+1]
    w_wrist    = direct[:, w_slot, COL_WX:COL_WZ+1]

    return {
        'frames': frames,
        'px': np.stack([px_shoulder, px_elbow, px_wrist], axis=1),  # (N, 3, 2)
        'vis': np.stack([vis_shoulder, vis_elbow, vis_wrist], axis=1),  # (N, 3)
        'world_init': np.stack([w_shoulder, w_elbow, w_wrist], axis=1),  # (N, 3, 3)
    }


def project_3d_to_2d(pts_3d, focal, cx, cy):
    """Weak perspective projection: project 3D (x,y,z) to 2D pixels.

    Uses a simple pinhole model:
        u = focal * X / Z + cx
        v = focal * Y / Z + cy

    pts_3d: (..., 3)  in camera coordinates
    Returns: (..., 2)  pixel coordinates
    """
    z = pts_3d[..., 2:3]
    z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    uv = focal * pts_3d[..., :2] / z
    uv[..., 0] += cx
    uv[..., 1] += cy
    return uv


def solve_arm_trajectory(track_data, side='right', verbose=True):
    """
    Joint optimization of camera params, bone lengths, and 3D positions.

    Decision variables:
      - focal: effective focal length (1 scalar)
      - cx, cy: principal point (2 scalars)
      - L_upper, L_fore: bone lengths (2 scalars)
      - Per-frame: 3D shoulder(x,y,z), elbow depth offset, wrist depth offset
        The shoulder XY is anchored to the 2D observation; only Z is free.
        The elbow and wrist XY are computed from bone-length + depth constraints,
        but for generality we optimize full 3D per joint.

    Simplified approach: optimize per-frame 3D positions for shoulder, elbow, wrist
    (3 joints * 3 coords * N frames) + 5 global params.

    For efficiency on large sequences, we use L-BFGS-B with analytical structure.
    """
    N = len(track_data['frames'])
    px_obs = track_data['px']          # (N, 3, 2) observed pixel coords
    vis = track_data['vis']            # (N, 3) visibility weights
    world_init = track_data['world_init']  # (N, 3, 3) initial 3D

    if verbose:
        print(f"  Frames: {N}")
        print(f"  Mean visibility: shoulder={vis[:,0].mean():.3f}, "
              f"elbow={vis[:,1].mean():.3f}, wrist={vis[:,2].mean():.3f}")

    # Estimate image center from observed pixel ranges
    all_px = px_obs.reshape(-1, 2)
    valid = np.isfinite(all_px).all(axis=1)
    cx_init = np.median(all_px[valid, 0])
    cy_init = np.median(all_px[valid, 1])

    # Estimate initial bone lengths from maximum 2D projection
    upper_2d = np.linalg.norm(px_obs[:, 0] - px_obs[:, 1], axis=1)  # shoulder-elbow
    fore_2d = np.linalg.norm(px_obs[:, 1] - px_obs[:, 2], axis=1)   # elbow-wrist
    L_upper_init = np.nanpercentile(upper_2d, 95)
    L_fore_init = np.nanpercentile(fore_2d, 95)

    if verbose:
        print(f"  Initial bone lengths (from 2D): upper={L_upper_init:.1f}px, fore={L_fore_init:.1f}px")

    # Initialize 3D positions from MediaPipe world landmarks
    # Scale them so they roughly match pixel coordinates
    world_flat = world_init.copy()  # (N, 3, 3)

    # Estimate a rough scale: map world coords to pixel space
    # MediaPipe world coords are in meters, centered at hip
    # We'll initialize with the 2D positions + a depth estimate
    pts_init = np.zeros((N, 3, 3))
    for j in range(3):
        pts_init[:, j, 0] = px_obs[:, j, 0]  # x = pixel x
        pts_init[:, j, 1] = px_obs[:, j, 1]  # y = pixel y
        # z = estimated depth; use a reasonable default
        pts_init[:, j, 2] = 2000.0  # ~2m in "focal-length units"

    # Estimate focal from the assumption that bone lengths in 3D should be
    # at least as large as 2D projections. At depth z, pixel_len = focal * 3D_len / z
    # So focal ~ pixel_len * z / 3D_len. With z~2000 and 3D~250mm upper arm:
    focal_init = 1000.0  # reasonable for a smartphone at ~1-2m

    # Pack variables: [focal, cx, cy, L_upper, L_fore, pts_3d(N*3*3)]
    n_global = 5
    n_per_frame = 9  # 3 joints * 3 coords
    n_vars = n_global + N * n_per_frame

    x0 = np.zeros(n_vars)
    x0[0] = focal_init
    x0[1] = cx_init
    x0[2] = cy_init
    x0[3] = L_upper_init
    x0[4] = L_fore_init
    x0[n_global:] = pts_init.ravel()

    # Weights for cost terms
    W_REPROJ = 1.0        # 2D reprojection error
    W_BONE = 50.0         # Bone length consistency
    W_SMOOTH = 2.0        # Temporal smoothness (acceleration penalty)
    W_HINGE = 10.0        # Elbow flexion limit penalty
    W_DEPTH_PRIOR = 0.01  # Weak prior: keep depth positive and reasonable

    vis_weights = np.clip(vis, 0.1, 1.0)  # minimum weight 0.1

    def unpack(x):
        focal = x[0]
        cx, cy = x[1], x[2]
        L_upper, L_fore = x[3], x[4]
        pts = x[n_global:].reshape(N, 3, 3)
        return focal, cx, cy, L_upper, L_fore, pts

    def cost(x):
        focal, cx, cy, L_upper, L_fore, pts = unpack(x)

        if focal < 100 or L_upper < 10 or L_fore < 10:
            return 1e12

        total = 0.0

        # 1. Reprojection error
        proj = project_3d_to_2d(pts, focal, cx, cy)  # (N, 3, 2)
        reproj_err = (proj - px_obs) ** 2  # (N, 3, 2)
        # Weight by visibility
        weighted_reproj = reproj_err.sum(axis=2) * vis_weights  # (N, 3)
        total += W_REPROJ * weighted_reproj.mean()

        # 2. Bone length consistency
        upper_vec = pts[:, 0] - pts[:, 1]  # shoulder - elbow
        fore_vec = pts[:, 2] - pts[:, 1]   # wrist - elbow
        upper_len = np.linalg.norm(upper_vec, axis=1)
        fore_len = np.linalg.norm(fore_vec, axis=1)

        bone_err = ((upper_len - L_upper) ** 2 + (fore_len - L_fore) ** 2)
        total += W_BONE * bone_err.mean()

        # 3. Temporal smoothness: penalize acceleration (second derivative)
        if N >= 3:
            accel = pts[2:] - 2 * pts[1:-1] + pts[:-2]  # (N-2, 3, 3)
            total += W_SMOOTH * (accel ** 2).mean()

        # 4. Elbow hinge limit: 0-150 degrees
        for i in range(N):
            angle = elbow_flexion_3d(pts[i, 0], pts[i, 1], pts[i, 2])
            if angle < 0:
                total += W_HINGE * angle ** 2
            elif angle > 150:
                total += W_HINGE * (angle - 150) ** 2

        # 5. Depth prior: keep all joints at positive, reasonable depth
        depths = pts[:, :, 2]
        depth_penalty = np.sum(np.maximum(0, 500 - depths) ** 2)  # min depth 500
        depth_penalty += np.sum(np.maximum(0, depths - 10000) ** 2)  # max depth 10000
        total += W_DEPTH_PRIOR * depth_penalty / N

        return total

    # For large N, the per-frame hinge check in a loop is slow.
    # Vectorize the cost function:
    def cost_vectorized(x):
        focal, cx, cy, L_upper, L_fore, pts = unpack(x)

        if focal < 100 or L_upper < 10 or L_fore < 10:
            return 1e12

        total = 0.0

        # 1. Reprojection
        z = pts[:, :, 2:3]
        z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
        proj_xy = focal * pts[:, :, :2] / z_safe
        proj_xy[:, :, 0] += cx
        proj_xy[:, :, 1] += cy
        reproj_err = ((proj_xy - px_obs) ** 2).sum(axis=2) * vis_weights
        total += W_REPROJ * reproj_err.mean()

        # 2. Bone lengths
        upper_vec = pts[:, 0] - pts[:, 1]
        fore_vec = pts[:, 2] - pts[:, 1]
        upper_len = np.linalg.norm(upper_vec, axis=1)
        fore_len = np.linalg.norm(fore_vec, axis=1)
        total += W_BONE * ((upper_len - L_upper)**2 + (fore_len - L_fore)**2).mean()

        # 3. Temporal smoothness
        if N >= 3:
            accel = pts[2:] - 2*pts[1:-1] + pts[:-2]
            total += W_SMOOTH * (accel**2).mean()

        # 4. Elbow hinge (vectorized)
        # flexion = 180 - acos(dot(upper,fore)/(|upper|*|fore|))
        dot_uf = (upper_vec * fore_vec).sum(axis=1)
        cos_a = np.clip(dot_uf / (np.maximum(upper_len, 1e-8) * np.maximum(fore_len, 1e-8)), -1, 1)
        flexion = 180.0 - np.degrees(np.arccos(cos_a))
        hinge_lo = np.maximum(0, -flexion)**2
        hinge_hi = np.maximum(0, flexion - 150)**2
        total += W_HINGE * (hinge_lo + hinge_hi).mean()

        # 5. Depth prior
        depths = pts[:, :, 2]
        total += W_DEPTH_PRIOR * (
            np.sum(np.maximum(0, 500 - depths)**2) +
            np.sum(np.maximum(0, depths - 10000)**2)
        ) / N

        return total

    # Bounds
    bounds = []
    bounds.append((200, 5000))    # focal
    bounds.append((cx_init - 500, cx_init + 500))  # cx
    bounds.append((cy_init - 500, cy_init + 500))  # cy
    bounds.append((30, 1000))     # L_upper (pixels at depth)
    bounds.append((30, 1000))     # L_fore
    for i in range(N):
        for j in range(3):  # 3 joints
            bounds.append((None, None))  # x
            bounds.append((None, None))  # y
            bounds.append((300, 15000))  # z (depth must be positive)

    if verbose:
        print(f"  Variables: {n_vars} ({n_global} global + {N}×{n_per_frame} per-frame)")
        print(f"  Initial cost: {cost_vectorized(x0):.2f}")
        print("  Optimizing...", flush=True)

    t0 = time.time()
    result = minimize(
        cost_vectorized, x0,
        method='L-BFGS-B',
        bounds=bounds,
        options={
            'maxiter': 2000,
            'maxfun': 50000,
            'ftol': 1e-10,
            'gtol': 1e-7,
            'disp': verbose,
        }
    )
    elapsed = time.time() - t0

    if verbose:
        print(f"  Optimization: {result.message}")
        print(f"  Iterations: {result.nit}, Function evals: {result.nfev}")
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Final cost: {result.fun:.4f}")

    focal, cx, cy, L_upper, L_fore, pts = unpack(result.x)

    if verbose:
        print(f"  Optimized focal: {focal:.1f}")
        print(f"  Optimized bone lengths: upper={L_upper:.1f}, fore={L_fore:.1f}")

        # Verify bone lengths are >= max 2D projection
        opt_upper_len = np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1)
        opt_fore_len = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1)
        print(f"  Actual bone lengths: upper mean={opt_upper_len.mean():.1f} "
              f"(std={opt_upper_len.std():.2f}), "
              f"fore mean={opt_fore_len.mean():.1f} (std={opt_fore_len.std():.2f})")

        # Check reprojection error
        proj = project_3d_to_2d(pts, focal, cx, cy)
        reproj = np.sqrt(((proj - px_obs)**2).sum(axis=2))  # (N, 3) in pixels
        print(f"  Reprojection error (px): mean={reproj.mean():.2f}, max={reproj.max():.2f}")

    # Compute elbow flexion angles
    angles = np.zeros(N)
    for i in range(N):
        angles[i] = elbow_flexion_3d(pts[i, 0], pts[i, 1], pts[i, 2])

    return {
        'frames': track_data['frames'],
        'angles': angles,
        'focal': focal,
        'cx': cx, 'cy': cy,
        'L_upper': L_upper,
        'L_fore': L_fore,
        'pts_3d': pts,
        'optimization': {
            'success': result.success,
            'message': result.message,
            'iterations': result.nit,
            'function_evals': result.nfev,
            'time_seconds': elapsed,
            'final_cost': float(result.fun),
        }
    }



# COMFI Crouching reference elbow flexion angles (from marker-based mocap).
# Keyed by "subject-camera-frame".  Avoids CI dependency on results.json.
COMFI_CROUCHING_REF = {
    "1012-0-58":   {"rightElbow": 37.5402, "leftElbow": 37.3833},
    "1012-0-153":  {"rightElbow": 61.6568, "leftElbow": 59.2201},
    "1012-0-248":  {"rightElbow": 56.2163, "leftElbow": 61.8973},
    "1012-0-344":  {"rightElbow": 49.6453, "leftElbow": 57.1324},
    "1012-0-439":  {"rightElbow": 66.9685, "leftElbow": 57.5584},
    "1012-0-534":  {"rightElbow": 49.6424, "leftElbow": 47.0222},
    "1012-0-629":  {"rightElbow": 54.0463, "leftElbow": 56.0887},
    "1012-0-724":  {"rightElbow": 68.5055, "leftElbow": 64.3492},
    "1012-0-819":  {"rightElbow": 28.8515, "leftElbow": 37.1558},
    "1012-0-915":  {"rightElbow": 73.0039, "leftElbow": 63.5930},
    "1012-0-1010": {"rightElbow": 38.8266, "leftElbow": 43.9651},
    "1012-0-1105": {"rightElbow": 37.9713, "leftElbow": 36.2511},
    "1012-2-58":   {"rightElbow": 37.5402, "leftElbow": 37.3833},
    "1012-2-153":  {"rightElbow": 61.6568, "leftElbow": 59.2201},
    "1012-2-248":  {"rightElbow": 56.2163, "leftElbow": 61.8973},
    "1012-2-344":  {"rightElbow": 49.6453, "leftElbow": 57.1324},
    "1012-2-439":  {"rightElbow": 66.9685, "leftElbow": 57.5584},
    "1012-2-534":  {"rightElbow": 49.6424, "leftElbow": 47.0222},
    "1012-2-629":  {"rightElbow": 54.0463, "leftElbow": 56.0887},
    "1012-2-724":  {"rightElbow": 68.5055, "leftElbow": 64.3492},
    "1012-2-819":  {"rightElbow": 28.8515, "leftElbow": 37.1558},
    "1012-2-915":  {"rightElbow": 73.0039, "leftElbow": 63.5930},
    "1012-2-1010": {"rightElbow": 38.8266, "leftElbow": 43.9651},
    "1012-2-1105": {"rightElbow": 37.9713, "leftElbow": 36.2511},
    "1118-0-42":   {"rightElbow": 44.2154, "leftElbow": 45.5216},
    "1118-0-111":  {"rightElbow": 48.0379, "leftElbow": 53.6283},
    "1118-0-181":  {"rightElbow": 53.1652, "leftElbow": 59.4049},
    "1118-0-250":  {"rightElbow": 42.7935, "leftElbow": 43.6748},
    "1118-0-320":  {"rightElbow": 40.3479, "leftElbow": 44.2086},
    "1118-0-389":  {"rightElbow": 47.8306, "leftElbow": 48.5066},
    "1118-0-459":  {"rightElbow": 46.5270, "leftElbow": 48.8235},
    "1118-0-528":  {"rightElbow": 47.2680, "leftElbow": 51.3263},
    "1118-0-598":  {"rightElbow": 52.3179, "leftElbow": 51.4906},
    "1118-0-667":  {"rightElbow": 50.3530, "leftElbow": 49.3102},
    "1118-0-737":  {"rightElbow": 52.3796, "leftElbow": 52.2797},
    "1118-0-806":  {"rightElbow": 43.8604, "leftElbow": 47.0905},
    "1118-2-42":   {"rightElbow": 44.2154, "leftElbow": 45.5216},
    "1118-2-111":  {"rightElbow": 48.0379, "leftElbow": 53.6283},
    "1118-2-181":  {"rightElbow": 53.1652, "leftElbow": 59.4049},
    "1118-2-250":  {"rightElbow": 42.7935, "leftElbow": 43.6748},
    "1118-2-320":  {"rightElbow": 40.3479, "leftElbow": 44.2086},
    "1118-2-389":  {"rightElbow": 47.8306, "leftElbow": 48.5066},
    "1118-2-459":  {"rightElbow": 46.5270, "leftElbow": 48.8235},
    "1118-2-528":  {"rightElbow": 47.2680, "leftElbow": 51.3263},
    "1118-2-598":  {"rightElbow": 52.3179, "leftElbow": 51.4906},
    "1118-2-667":  {"rightElbow": 50.3530, "leftElbow": 49.3102},
    "1118-2-737":  {"rightElbow": 52.3796, "leftElbow": 52.2797},
    "1118-2-806":  {"rightElbow": 43.8604, "leftElbow": 47.0905},
}


def compare_to_reference(solver_result, results_path, subject, task, camera, side='right'):
    """Compare solver angles against COMFI reference.

    First tries results_path JSON file; falls back to embedded constants
    for the Crouching task so the solver is self-contained in CI.
    """
    angle_key = f'{side}Elbow'
    ref_frames = {}

    # Try loading from file first
    if results_path and Path(results_path).exists():
        ref_data = json.loads(Path(results_path).read_text())
        for row in ref_data['rows']:
            if (row['subject'] == subject and row['task'] == task and
                row['camera'] == camera and angle_key in row['expected']):
                ref_frames[row['frame']] = row['expected'][angle_key]

    # Fall back to embedded constants for Crouching
    if not ref_frames and task == 'Crouching':
        for key, angles in COMFI_CROUCHING_REF.items():
            parts = key.split('-')
            if parts[0] == subject and int(parts[1]) == camera and angle_key in angles:
                ref_frames[int(parts[2])] = angles[angle_key]

    if not ref_frames:
        print(f"  No reference data for {subject}/{task}/cam{camera}/{angle_key}")
        return None

    frames = solver_result['frames']
    angles = solver_result['angles']

    matched = []
    for ref_frame, ref_angle in sorted(ref_frames.items()):
        # Find nearest solver frame
        idx = np.argmin(np.abs(frames - ref_frame))
        if abs(frames[idx] - ref_frame) <= 2:  # within 2 frames tolerance
            matched.append({
                'frame': int(ref_frame),
                'reference': ref_angle,
                'predicted': float(angles[idx]),
                'error': float(angles[idx] - ref_angle),
                'abs_error': float(abs(angles[idx] - ref_angle)),
            })

    if not matched:
        print("  No frame matches found")
        return None

    abs_errors = [m['abs_error'] for m in matched]
    errors = [m['error'] for m in matched]

    mae = np.mean(abs_errors)
    p90 = np.percentile(abs_errors, 90)
    bias = np.mean(errors)

    # Correlation
    refs = np.array([m['reference'] for m in matched])
    preds = np.array([m['predicted'] for m in matched])
    if len(refs) > 2 and np.std(refs) > 0 and np.std(preds) > 0:
        corr = np.corrcoef(refs, preds)[0, 1]
    else:
        corr = float('nan')

    report = {
        'angle_key': angle_key,
        'n_matched': len(matched),
        'mae': float(mae),
        'p90': float(p90),
        'bias': float(bias),
        'correlation': float(corr),
        'frames': matched,
    }

    # Check frame 344 specifically
    f344 = [m for m in matched if m['frame'] == 344]
    if f344:
        report['frame_344'] = f344[0]

    return report


def main():
    if len(sys.argv) < 5:
        print("Usage: temporal_solver_v2.py <tracks_npz> <subject> <task> <camera>")
        print("  Optional: --side left|right (default: right)")
        print("  Optional: --results-path <path> (default: comfi-results-heavy/results.json)")
        sys.exit(1)

    npz_path = sys.argv[1]
    subject = sys.argv[2]
    task = sys.argv[3]
    camera = int(sys.argv[4])

    side = 'right'
    results_path = 'comfi-results-heavy/results.json'

    for i, arg in enumerate(sys.argv[5:], 5):
        if arg == '--side' and i + 1 < len(sys.argv):
            side = sys.argv[i + 1]
        elif arg == '--results-path' and i + 1 < len(sys.argv):
            results_path = sys.argv[i + 1]

    print(f"Temporal Solver v2: Joint Optimization")
    print(f"  Input: {npz_path}")
    print(f"  Subject: {subject}, Task: {task}, Camera: {camera}, Side: {side}")
    print()

    track_data = load_tracks(npz_path, side=side)
    result = solve_arm_trajectory(track_data, side=side, verbose=True)

    print()
    print("--- Elbow Flexion Angles ---")
    print(f"  Range: {result['angles'].min():.1f}° - {result['angles'].max():.1f}°")
    print(f"  Mean: {result['angles'].mean():.1f}°")
    print(f"  Std: {result['angles'].std():.1f}°")

    # Compare to reference
    if Path(results_path).exists():
        print()
        print("--- Comparison to COMFI Reference ---")
        comparison = compare_to_reference(result, results_path, subject, task, camera, side)
        if comparison:
            print(f"  Matched frames: {comparison['n_matched']}")
            print(f"  MAE: {comparison['mae']:.2f}°")
            print(f"  P90: {comparison['p90']:.2f}°")
            print(f"  Bias: {comparison['bias']:.2f}°")
            print(f"  Correlation: {comparison['correlation']:.3f}")
            if 'frame_344' in comparison:
                f = comparison['frame_344']
                print(f"  Frame 344: predicted={f['predicted']:.2f}°, "
                      f"reference={f['reference']:.2f}°, error={f['abs_error']:.2f}°")

            # Save results
            out_dir = Path('solver-results')
            out_dir.mkdir(exist_ok=True)
            out_file = out_dir / f'{subject}-{task}-{camera}-{side}-v2.json'
            output = {
                'solver': 'temporal_solver_v2',
                'subject': subject,
                'task': task,
                'camera': camera,
                'side': side,
                'optimization': result['optimization'],
                'camera_params': {
                    'focal': result['focal'],
                    'cx': result['cx'],
                    'cy': result['cy'],
                },
                'bone_lengths': {
                    'upper': result['L_upper'],
                    'forearm': result['L_fore'],
                },
                'comparison': comparison,
            }
            out_file.write_text(json.dumps(output, indent=2))
            print(f"\n  Results saved to {out_file}")
    else:
        print(f"\n  Reference not found at {results_path}, skipping comparison")

    return result


if __name__ == '__main__':
    main()

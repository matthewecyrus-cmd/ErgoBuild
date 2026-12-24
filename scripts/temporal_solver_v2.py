#!/usr/bin/env python3
"""
temporal_solver_v2.py
CPU-only, Apache/MIT-clean sparse-Jacobian temporal 3D arm solver.

Upgrades over v1:
  1. Sparse Jacobian (`jac_sparsity`) for scipy.optimize.least_squares(method="trf"):
     Each residual depends only on (L_u, L_f) and frame t (plus t+1 for smoothness),
     cutting CPU solve time dramatically vs. dense finite-difference L-BFGS-B.
  2. Two-hypothesis depth initialization ("toward camera" vs "away from camera")
     to break foreshortening mirror ambiguity on clips like Frame 344.
  3. Hard box bounds on bone lengths (L_u >= max 2D upper-arm projection,
     L_f >= max 2D forearm projection) so 3D lengths never fall below 2D projections.
  4. Decoupled JSON saving + built-in audit metrics (contradictions, wall-clock
     time, convergence flag, winning depth branch).

Zero neural-network dependencies: pure NumPy + SciPy.
Input tracks NPZ shape: (N, 2, 16, 7)
  - Columns 0, 1: pixel (x, y)
  - Column 6: visibility score
  - Slots: 1=right_shoulder, 3=right_elbow, 5=right_wrist

Usage:
  python temporal_solver_v2.py <tracks_npz> <subject> <task> <camera>
  python temporal_solver_v2.py tracks.npz --out-json results.json --compare-frames 0 344 688
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

RIGHT_SHOULDER_SLOT = 1
RIGHT_ELBOW_SLOT = 3
RIGHT_WRIST_SLOT = 5
LEFT_SHOULDER_SLOT = 0
LEFT_ELBOW_SLOT = 2
LEFT_WRIST_SLOT = 4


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


def load_right_arm_tracks(npz_path: str, person_idx: int = 0, side: str = "right"):
    data = np.load(npz_path)
    arr = data["tracks"] if "tracks" in data else data[data.files[0]]
    if arr.ndim != 4 or arr.shape[2] < 6 or arr.shape[3] < 7:
        raise ValueError(f"Expected shape (N, 2, 16, 7), got {arr.shape}")

    if side == "right":
        s_slot, e_slot, w_slot = RIGHT_SHOULDER_SLOT, RIGHT_ELBOW_SLOT, RIGHT_WRIST_SLOT
    else:
        s_slot, e_slot, w_slot = LEFT_SHOULDER_SLOT, LEFT_ELBOW_SLOT, LEFT_WRIST_SLOT

    S_xy = arr[:, person_idx, s_slot, :2].astype(np.float64)
    E_xy = arr[:, person_idx, e_slot, :2].astype(np.float64)
    W_xy = arr[:, person_idx, w_slot, :2].astype(np.float64)

    S_vis = arr[:, person_idx, s_slot, 6].astype(np.float64)
    E_vis = arr[:, person_idx, e_slot, 6].astype(np.float64)
    W_vis = arr[:, person_idx, w_slot, 6].astype(np.float64)

    frames = data["frames"] if "frames" in data else np.arange(arr.shape[0])
    return S_xy, E_xy, W_xy, S_vis, E_vis, W_vis, frames


def compute_flexion_deg(S: np.ndarray, E: np.ndarray, W: np.ndarray) -> np.ndarray:
    u = E - S
    v = W - E
    u_norm = np.linalg.norm(u, axis=-1)
    v_norm = np.linalg.norm(v, axis=-1)
    cos_t = np.sum(u * v, axis=-1) / np.clip(u_norm * v_norm, 1e-8, None)
    return np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))


def build_jac_sparsity(N: int) -> lil_matrix:
    """
    Parameter layout (length 2 + 2*N):
      x[0]           = L_u
      x[1]           = L_f
      x[2 : 2+N]     = dz_E  (z_elbow - z_shoulder)
      x[2+N : 2+2*N] = dz_W  (z_wrist - z_elbow)

    Residual layout (length 7*N - 2):
      [0     : N]      r_len_u   -> depends on L_u, dz_E[t]
      [N     : 2*N]    r_len_f   -> depends on L_f, dz_W[t]
      [2*N   : 3*N-1]  r_sm_E    -> depends on L_u, dz_E[t], dz_E[t+1]
      [3*N-1 : 4*N-2]  r_sm_W    -> depends on L_f, dz_W[t], dz_W[t+1]
      [4*N-2 : 5*N-2]  r_hinge   -> depends on dz_E[t], dz_W[t]
      [5*N-2 : 6*N-2]  r_reg_E   -> depends on L_u, dz_E[t]  (L2 depth regularization)
      [6*N-2 : 7*N-2]  r_reg_W   -> depends on L_f, dz_W[t]  (L2 depth regularization)
    """
    n_vars = 2 + 2 * N
    n_res = 7 * N - 2
    S = lil_matrix((n_res, n_vars), dtype=int)

    for t in range(N):
        # r_len_u[t]
        S[t, 0] = 1
        S[t, 2 + t] = 1
        # r_len_f[t]
        S[N + t, 1] = 1
        S[N + t, 2 + N + t] = 1
        # r_hinge[t]
        hr = 4 * N - 2 + t
        S[hr, 2 + t] = 1
        S[hr, 2 + N + t] = 1
        # r_reg_E[t] — L2 depth regularization (depends on L_u and dz_E[t])
        S[5 * N - 2 + t, [0, 2 + t]] = 1
        # r_reg_W[t] — L2 depth regularization (depends on L_f and dz_W[t])
        S[6 * N - 2 + t, [1, 2 + N + t]] = 1

    for t in range(N - 1):
        # r_sm_E[t]
        re = 2 * N + t
        S[re, 0] = 1
        S[re, 2 + t] = 1
        S[re, 2 + t + 1] = 1
        # r_sm_W[t]
        rw = 3 * N - 1 + t
        S[rw, 1] = 1
        S[rw, 2 + N + t] = 1
        S[rw, 2 + N + t + 1] = 1

    return S


def solve_single_hypothesis(
    S_xy: np.ndarray,
    E_xy: np.ndarray,
    W_xy: np.ndarray,
    vis_u: np.ndarray,
    vis_f: np.ndarray,
    d2d_u: np.ndarray,
    d2d_f: np.ndarray,
    sign_E: float,
    sign_W: float,
    sparsity: lil_matrix,
    w_len: float = 10.0,
    w_smooth: float = 2.5,
    w_hinge: float = 6.0,
    w_reg: float = 0.5,
    max_flex_deg: float = 150.0,
    max_nfev: int = 200,
):
    N = S_xy.shape[0]
    # Lower bounds: 3D bone length must >= longest 2D projection
    lb_u = float(np.max(d2d_u))
    lb_f = float(np.max(d2d_f))
    # Init at 98th percentile × 1.02, but never below lower bound
    L_u_init = max(lb_u * 1.001, float(np.percentile(d2d_u, 98)) * 1.02)
    L_f_init = max(lb_f * 1.001, float(np.percentile(d2d_f, 98)) * 1.02)

    dz_E_init = sign_E * np.sqrt(np.maximum(0.0, L_u_init**2 - d2d_u**2))
    dz_W_init = sign_W * np.sqrt(np.maximum(0.0, L_f_init**2 - d2d_f**2))

    x0 = np.concatenate(([L_u_init, L_f_init], dz_E_init, dz_W_init))
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0] = lb_u
    lb[1] = lb_f

    max_cos = np.cos(np.radians(max_flex_deg))
    u_xy = E_xy - S_xy
    v_xy = W_xy - E_xy

    def residuals(x):
        L_u, L_f = x[0], x[1]
        dz_E = x[2 : 2 + N]
        dz_W = x[2 + N : 2 + 2 * N]

        u_len = np.sqrt(d2d_u**2 + dz_E**2 + 1e-8)
        f_len = np.sqrt(d2d_f**2 + dz_W**2 + 1e-8)

        r_len_u = w_len * vis_u * (u_len - L_u) / max(L_u, 1.0)
        r_len_f = w_len * vis_f * (f_len - L_f) / max(L_f, 1.0)

        r_sm_E = w_smooth * np.diff(dz_E) / max(L_u, 1.0)
        r_sm_W = w_smooth * np.diff(dz_W) / max(L_f, 1.0)

        dot_uv = u_xy[:, 0] * v_xy[:, 0] + u_xy[:, 1] * v_xy[:, 1] + dz_E * dz_W
        cos_theta = dot_uv / np.clip(u_len * f_len, 1e-8, None)
        viol_high = np.maximum(0.0, max_cos - cos_theta)
        viol_low = np.maximum(0.0, cos_theta - 1.0)
        r_hinge = w_hinge * (viol_high + viol_low)

        # L2 depth regularization: prefer smaller depth offsets (closer to 2D observation)
        # This prevents the solver from pushing all angles to the hinge ceiling
        r_reg_E = w_reg * dz_E / max(L_u, 1.0)
        r_reg_W = w_reg * dz_W / max(L_f, 1.0)

        return np.concatenate((r_len_u, r_len_f, r_sm_E, r_sm_W, r_hinge, r_reg_E, r_reg_W))

    res = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        jac_sparsity=sparsity,
        method="trf",
        max_nfev=max_nfev,
    )
    return res


def solve_temporal_arm_v2(
    S_xy: np.ndarray,
    E_xy: np.ndarray,
    W_xy: np.ndarray,
    S_vis: np.ndarray,
    E_vis: np.ndarray,
    W_vis: np.ndarray,
    w_len: float = 10.0,
    w_smooth: float = 2.5,
    w_hinge: float = 6.0,
    w_reg: float = 0.5,
    max_flex_deg: float = 150.0,
    max_nfev: int = 200,
):
    t0 = time.perf_counter()
    N = S_xy.shape[0]
    vis_u = np.sqrt(np.clip(S_vis * E_vis, 0.0, 1.0))
    vis_f = np.sqrt(np.clip(E_vis * W_vis, 0.0, 1.0))

    d2d_u = np.linalg.norm(E_xy - S_xy, axis=1)
    d2d_f = np.linalg.norm(W_xy - E_xy, axis=1)

    sparsity = build_jac_sparsity(N)

    # Two-hypothesis depth initialization to break foreshortening mirror ambiguity
    hypotheses = [
        ("elbow_forward_wrist_back", +1.0, -1.0),
        ("elbow_back_wrist_forward", -1.0, +1.0),
    ]

    best_label = None
    best_res = None
    branch_costs = {}

    for label, sE, sW in hypotheses:
        res = solve_single_hypothesis(
            S_xy, E_xy, W_xy, vis_u, vis_f, d2d_u, d2d_f,
            sign_E=sE, sign_W=sW, sparsity=sparsity,
            w_len=w_len, w_smooth=w_smooth, w_hinge=w_hinge, w_reg=w_reg,
            max_flex_deg=max_flex_deg, max_nfev=max_nfev,
        )
        branch_costs[label] = round(float(res.cost), 6)
        if best_res is None or res.cost < best_res.cost:
            best_res = res
            best_label = label

    elapsed_s = time.perf_counter() - t0
    L_u_opt, L_f_opt = float(best_res.x[0]), float(best_res.x[1])
    dz_E_opt = best_res.x[2 : 2 + N]
    dz_W_opt = best_res.x[2 + N : 2 + 2 * N]

    S_3d = np.column_stack((S_xy, np.zeros(N)))
    E_3d = np.column_stack((E_xy, dz_E_opt))
    W_3d = np.column_stack((W_xy, dz_E_opt + dz_W_opt))

    angles_3d = compute_flexion_deg(S_3d, E_3d, W_3d)
    angles_2d = compute_flexion_deg(
        np.column_stack((S_xy, np.zeros(N))),
        np.column_stack((E_xy, np.zeros(N))),
        np.column_stack((W_xy, np.zeros(N))),
    )

    contradictions_u = int(np.sum(np.linalg.norm(E_3d - S_3d, axis=1) < d2d_u - 1e-6))
    contradictions_f = int(np.sum(np.linalg.norm(W_3d - E_3d, axis=1) < d2d_f - 1e-6))

    summary = {
        "frames": int(N),
        "elapsed_seconds": round(elapsed_s, 3),
        "winning_branch": best_label,
        "branch_costs": branch_costs,
        "solver_success": bool(best_res.success),
        "solver_nfev": int(best_res.nfev),
        "solver_cost": round(float(best_res.cost), 6),
        "L_upper_px": round(L_u_opt, 3),
        "L_forearm_px": round(L_f_opt, 3),
        "upper_length_contradictions": contradictions_u,
        "forearm_length_contradictions": contradictions_f,
        "mean_2d_angle_deg": round(float(np.mean(angles_2d)), 2),
        "mean_solved_3d_angle_deg": round(float(np.mean(angles_3d)), 2),
    }

    return angles_3d, angles_2d, summary


def compare_to_reference(angles_3d, frames, subject, task, camera, side="right",
                         results_path=None):
    """Compare solver angles against COMFI reference.

    Uses results_path JSON if present, falls back to embedded constants
    for the Crouching task.
    """
    angle_key = f"{side}Elbow"
    ref_frames = {}

    # Try loading from file
    if results_path and Path(results_path).exists():
        ref_data = json.loads(Path(results_path).read_text())
        for row in ref_data["rows"]:
            if (row["subject"] == subject and row["task"] == task and
                row["camera"] == camera and angle_key in row["expected"]):
                ref_frames[row["frame"]] = row["expected"][angle_key]

    # Fall back to embedded constants for Crouching
    if not ref_frames and task == "Crouching":
        for key, angles in COMFI_CROUCHING_REF.items():
            parts = key.split("-")
            if parts[0] == subject and int(parts[1]) == camera and angle_key in angles:
                ref_frames[int(parts[2])] = angles[angle_key]

    if not ref_frames:
        return None

    matched = []
    for ref_frame, ref_angle in sorted(ref_frames.items()):
        idx = np.argmin(np.abs(frames - ref_frame))
        if abs(int(frames[idx]) - ref_frame) <= 2:
            matched.append({
                "frame": int(ref_frame),
                "reference": ref_angle,
                "predicted": round(float(angles_3d[idx]), 3),
                "error": round(float(angles_3d[idx] - ref_angle), 3),
                "abs_error": round(float(abs(angles_3d[idx] - ref_angle)), 3),
            })

    if not matched:
        return None

    abs_errors = [m["abs_error"] for m in matched]
    errors = [m["error"] for m in matched]
    refs = np.array([m["reference"] for m in matched])
    preds = np.array([m["predicted"] for m in matched])

    if len(refs) > 2 and np.std(refs) > 0 and np.std(preds) > 0:
        corr = float(np.corrcoef(refs, preds)[0, 1])
    else:
        corr = float("nan")

    report = {
        "angle_key": angle_key,
        "n_matched": len(matched),
        "mae": round(float(np.mean(abs_errors)), 3),
        "p90": round(float(np.percentile(abs_errors, 90)), 3),
        "bias": round(float(np.mean(errors)), 3),
        "correlation": round(corr, 4),
        "frames": matched,
    }

    f344 = [m for m in matched if m["frame"] == 344]
    if f344:
        report["frame_344"] = f344[0]

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Sparse-Jacobian temporal 3D arm solver v2"
    )
    parser.add_argument("tracks_npz", help="Path to (N, 2, 16, 7) tracks NPZ")
    parser.add_argument("subject", nargs="?", default=None,
                        help="COMFI subject ID (e.g. 1012)")
    parser.add_argument("task", nargs="?", default=None,
                        help="COMFI task name (e.g. Crouching)")
    parser.add_argument("camera", nargs="?", type=int, default=None,
                        help="Camera index (e.g. 0)")
    parser.add_argument("--side", default="right", choices=["right", "left"])
    parser.add_argument("--person-idx", type=int, default=0)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--results-path", default="comfi-results-heavy/results.json")
    parser.add_argument("--compare-frames", nargs="*", type=int, default=None)
    parser.add_argument("--max-nfev", type=int, default=200)
    args = parser.parse_args()

    S_xy, E_xy, W_xy, S_vis, E_vis, W_vis, frames = load_right_arm_tracks(
        args.tracks_npz, person_idx=args.person_idx, side=args.side,
    )

    print(f"Temporal Solver v2: Sparse-Jacobian Two-Hypothesis")
    print(f"  Input: {args.tracks_npz}")
    if args.subject:
        print(f"  Subject: {args.subject}, Task: {args.task}, Camera: {args.camera}")
    print(f"  Side: {args.side}, Frames: {len(frames)}")
    print()

    angles_3d, angles_2d, summary = solve_temporal_arm_v2(
        S_xy, E_xy, W_xy, S_vis, E_vis, W_vis,
        max_nfev=args.max_nfev,
    )

    print("--- Solver Summary ---")
    print(f"  Time: {summary['elapsed_seconds']:.3f}s")
    print(f"  Winner: {summary['winning_branch']}")
    for label, cost in summary["branch_costs"].items():
        marker = " <--" if label == summary["winning_branch"] else ""
        print(f"    {label}: cost={cost}{marker}")
    print(f"  Bone lengths: upper={summary['L_upper_px']:.1f}px, "
          f"forearm={summary['L_forearm_px']:.1f}px")
    print(f"  Contradictions: upper={summary['upper_length_contradictions']}, "
          f"forearm={summary['forearm_length_contradictions']}")
    print(f"  Convergence: {summary['solver_success']} (nfev={summary['solver_nfev']})")
    print()
    print("--- Elbow Flexion Angles ---")
    print(f"  2D mean: {summary['mean_2d_angle_deg']:.1f}°")
    print(f"  3D mean: {summary['mean_solved_3d_angle_deg']:.1f}°")
    print(f"  3D range: {angles_3d.min():.1f}° - {angles_3d.max():.1f}°")
    print(f"  3D std: {angles_3d.std():.1f}°")

    # Sample specific frames
    if args.compare_frames:
        sample_frames = args.compare_frames
    else:
        sample_frames = [0, len(frames) // 2, len(frames) - 1]
    samples = {}
    for f in sample_frames:
        if 0 <= f < len(angles_3d):
            samples[str(f)] = {
                "frame_idx": int(frames[f]) if f < len(frames) else f,
                "proj_2d_deg": round(float(angles_2d[f]), 2),
                "solved_3d_deg": round(float(angles_3d[f]), 2),
            }

    # COMFI comparison
    comparison = None
    if args.subject and args.task and args.camera is not None:
        print()
        print("--- Comparison to COMFI Reference ---")
        comparison = compare_to_reference(
            angles_3d, frames, args.subject, args.task, args.camera,
            side=args.side, results_path=args.results_path,
        )
        if comparison:
            print(f"  Matched frames: {comparison['n_matched']}")
            print(f"  MAE: {comparison['mae']:.2f}°")
            print(f"  P90: {comparison['p90']:.2f}°")
            print(f"  Bias: {comparison['bias']:.2f}°")
            print(f"  Correlation: {comparison['correlation']:.4f}")
            if "frame_344" in comparison:
                f = comparison["frame_344"]
                print(f"  Frame 344: predicted={f['predicted']:.2f}°, "
                      f"reference={f['reference']:.2f}°, error={f['abs_error']:.2f}°")
        else:
            print("  No reference data found")

    # Always save results
    out_dir = Path("solver-results")
    out_dir.mkdir(exist_ok=True)
    if args.out_json:
        out_file = Path(args.out_json)
    elif args.subject:
        out_file = out_dir / f"{args.subject}-{args.task}-{args.camera}-{args.side}-v2.json"
    else:
        out_file = out_dir / "solver-v2-results.json"

    payload = {
        "solver": "temporal_solver_v2_sparse",
        "summary": summary,
        "sample_frames": samples,
        "comparison": comparison,
        "right_elbow_deg": [round(float(a), 3) for a in angles_3d],
    }
    if args.subject:
        payload["subject"] = args.subject
        payload["task"] = args.task
        payload["camera"] = args.camera
        payload["side"] = args.side

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"\n  Results saved to {out_file}")


if __name__ == "__main__":
    main()

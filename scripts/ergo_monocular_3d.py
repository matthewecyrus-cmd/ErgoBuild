#!/usr/bin/env python3
"""
ergo_monocular_3d.py
Standalone CPU-only monocular 3D pose & ergonomics arm solver (Option B).

Uses:
  - Asymmetric depth tie-breaking (optional world-Z prior from MediaPipe / external
    estimator, or automatic elbow-back anatomical prior) to break foreshortening
    mirror ambiguity on single-camera views like cam 0.
  - Sparse-Jacobian trust-region solver (scipy.optimize.least_squares, method="trf")
    with hard bone-length lower bounds and L2 depth regularization (7*N - 2 residuals).
  - Automatic camera-angle / foreshortening gating that flags frames where a limb
    points nearly straight at the lens (d2d / L < threshold).
  - Landmark visibility gating (default threshold: 0.65).
  - Zero GPU requirement; pure NumPy + SciPy.

Input tracks NPZ shape: (N, 2, 16, 7)
  - Columns 0, 1: pixel (x, y)
  - Column 6: visibility score
  - Slots: 0=left_shoulder, 1=right_shoulder, 2=left_elbow, 3=right_elbow,
           4=left_wrist, 5=right_wrist

Optional prior NPZ/NPY: shape (N, 2) or (N,) giving rough signed dz_E / dz_W
(e.g., MediaPipe world_landmarks Z deltas) to anchor depth direction during
heavy foreshortening.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ARM_SLOTS = {
    "left": (0, 2, 4),   # shoulder, elbow, wrist
    "right": (1, 3, 5),
}


def compute_flexion_deg(S: np.ndarray, E: np.ndarray, W: np.ndarray) -> np.ndarray:
    u = E - S
    v = W - E
    u_norm = np.linalg.norm(u, axis=-1)
    v_norm = np.linalg.norm(v, axis=-1)
    cos_t = np.sum(u * v, axis=-1) / np.clip(u_norm * v_norm, 1e-8, None)
    return np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))


def build_sparsity_7n(N: int) -> lil_matrix:
    """
    Parameter layout (length 2 + 2*N):
      x[0]           = L_u
      x[1]           = L_f
      x[2 : 2+N]     = dz_E  (z_elbow - z_shoulder)
      x[2+N : 2+2*N] = dz_W  (z_wrist - z_elbow)

    Residual layout (length 7*N - 2):
      [0     : N]      r_len_u   -> L_u, dz_E[t]
      [N     : 2*N]    r_len_f   -> L_f, dz_W[t]
      [2*N   : 3*N-1]  r_sm_E    -> L_u, dz_E[t], dz_E[t+1]
      [3*N-1 : 4*N-2]  r_sm_W    -> L_f, dz_W[t], dz_W[t+1]
      [4*N-2 : 5*N-2]  r_hinge   -> dz_E[t], dz_W[t]
      [5*N-2 : 6*N-2]  r_prior_E -> L_u, dz_E[t]  (asymmetric depth anchor / L2 reg)
      [6*N-2 : 7*N-2]  r_prior_W -> L_f, dz_W[t]  (asymmetric depth anchor / L2 reg)
    """
    n_vars = 2 + 2 * N
    n_res = 7 * N - 2
    S = lil_matrix((n_res, n_vars), dtype=int)

    for t in range(N):
        S[t, [0, 2 + t]] = 1
        S[N + t, [1, 2 + N + t]] = 1
        S[4 * N - 2 + t, [2 + t, 2 + N + t]] = 1
        S[5 * N - 2 + t, [0, 2 + t]] = 1
        S[6 * N - 2 + t, [1, 2 + N + t]] = 1

    for t in range(N - 1):
        S[2 * N + t, [0, 2 + t, 2 + t + 1]] = 1
        S[3 * N - 1 + t, [1, 2 + N + t, 2 + N + t + 1]] = 1

    return S


def solve_arm_asymmetric(
    S_xy: np.ndarray,
    E_xy: np.ndarray,
    W_xy: np.ndarray,
    S_vis: np.ndarray,
    E_vis: np.ndarray,
    W_vis: np.ndarray,
    prior_dz_E: np.ndarray | None = None,
    prior_dz_W: np.ndarray | None = None,
    vis_thresh: float = 0.65,
    foreshorten_ratio_warn: float = 0.55,
    w_len: float = 10.0,
    w_smooth: float = 2.5,
    w_hinge: float = 6.0,
    w_prior: float = 0.35,
    max_flex_deg: float = 150.0,
    max_nfev: int = 200,
) -> dict:
    t0 = time.perf_counter()
    N = S_xy.shape[0]

    # Visibility gating: zero out bone-length penalty on occluded/low-confidence frames
    vis_u = np.sqrt(np.clip(S_vis * E_vis, 0.0, 1.0))
    vis_f = np.sqrt(np.clip(E_vis * W_vis, 0.0, 1.0))
    gate_u = np.where(vis_u >= vis_thresh, vis_u, 0.05 * vis_u)
    gate_f = np.where(vis_f >= vis_thresh, vis_f, 0.05 * vis_f)

    d2d_u = np.linalg.norm(E_xy - S_xy, axis=1)
    d2d_f = np.linalg.norm(W_xy - E_xy, axis=1)

    # Hard lower bounds & feasible initialization
    lb_u = float(np.max(d2d_u))
    lb_f = float(np.max(d2d_f))
    L_u_init = max(lb_u * 1.001, float(np.percentile(d2d_u, 98)) * 1.02)
    L_f_init = max(lb_f * 1.001, float(np.percentile(d2d_f, 98)) * 1.02)

    # Asymmetric depth target (breaks symmetric mirror basin)
    if prior_dz_E is not None:
        target_sign_E = np.where(prior_dz_E >= 0, 1.0, -1.0)
    else:
        # Default anatomical prior: elbow slightly forward/neutral, wrist back
        target_sign_E = np.ones(N, dtype=np.float64)

    if prior_dz_W is not None:
        target_sign_W = np.where(prior_dz_W >= 0, 1.0, -1.0)
    else:
        target_sign_W = -np.ones(N, dtype=np.float64)

    dz_E_mag = np.sqrt(np.maximum(0.0, L_u_init**2 - d2d_u**2))
    dz_W_mag = np.sqrt(np.maximum(0.0, L_f_init**2 - d2d_f**2))

    if prior_dz_E is not None:
        target_E = prior_dz_E
    else:
        target_E = 0.25 * target_sign_E * dz_E_mag

    if prior_dz_W is not None:
        target_W = prior_dz_W
    else:
        target_W = 0.25 * target_sign_W * dz_W_mag

    x0 = np.concatenate((
        [L_u_init, L_f_init],
        target_sign_E * dz_E_mag,
        target_sign_W * dz_W_mag,
    ))
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0] = lb_u
    lb[1] = lb_f

    sparsity = build_sparsity_7n(N)
    u_xy = E_xy - S_xy
    v_xy = W_xy - E_xy
    max_cos = np.cos(np.radians(max_flex_deg))

    # Apply stronger tie-breaking weight specifically on foreshortened frames
    ratio_u_init = d2d_u / max(L_u_init, 1e-6)
    ratio_f_init = d2d_f / max(L_f_init, 1e-6)
    boost_E = np.where(ratio_u_init < foreshorten_ratio_warn, 2.5, 1.0)
    boost_W = np.where(ratio_f_init < foreshorten_ratio_warn, 2.5, 1.0)

    def residuals(x):
        L_u, L_f = x[0], x[1]
        dz_E = x[2 : 2 + N]
        dz_W = x[2 + N : 2 + 2 * N]

        u_len = np.sqrt(d2d_u**2 + dz_E**2 + 1e-8)
        f_len = np.sqrt(d2d_f**2 + dz_W**2 + 1e-8)

        r_len_u = w_len * gate_u * (u_len - L_u) / max(L_u, 1.0)
        r_len_f = w_len * gate_f * (f_len - L_f) / max(L_f, 1.0)
        r_sm_E = w_smooth * np.diff(dz_E) / max(L_u, 1.0)
        r_sm_W = w_smooth * np.diff(dz_W) / max(L_f, 1.0)

        dot_uv = u_xy[:, 0] * v_xy[:, 0] + u_xy[:, 1] * v_xy[:, 1] + dz_E * dz_W
        cos_t = dot_uv / np.clip(u_len * f_len, 1e-8, None)
        r_hinge = w_hinge * (np.maximum(0.0, max_cos - cos_t) + np.maximum(0.0, cos_t - 1.0))

        # Asymmetric depth prior (breaks mirror symmetry)
        r_prior_E = w_prior * boost_E * (dz_E - target_E) / max(L_u, 1.0)
        r_prior_W = w_prior * boost_W * (dz_W - target_W) / max(L_f, 1.0)

        return np.concatenate((r_len_u, r_len_f, r_sm_E, r_sm_W, r_hinge, r_prior_E, r_prior_W))

    res = least_squares(
        residuals,
        x0,
        bounds=(lb, ub),
        jac_sparsity=sparsity,
        method="trf",
        max_nfev=max_nfev,
    )

    L_u_opt, L_f_opt = float(res.x[0]), float(res.x[1])
    dz_E_opt = res.x[2 : 2 + N]
    dz_W_opt = res.x[2 + N : 2 + 2 * N]

    S_3d = np.column_stack((S_xy, np.zeros(N)))
    E_3d = np.column_stack((E_xy, dz_E_opt))
    W_3d = np.column_stack((W_xy, dz_E_opt + dz_W_opt))

    angles_3d = compute_flexion_deg(S_3d, E_3d, W_3d)
    angles_2d = compute_flexion_deg(
        np.column_stack((S_xy, np.zeros(N))),
        np.column_stack((E_xy, np.zeros(N))),
        np.column_stack((W_xy, np.zeros(N))),
    )

    # Automatic camera-angle / foreshortening warning flags
    ratio_u = d2d_u / max(L_u_opt, 1e-6)
    ratio_f = d2d_f / max(L_f_opt, 1e-6)
    foreshortened_mask = (ratio_u < foreshorten_ratio_warn) | (ratio_f < foreshorten_ratio_warn)
    low_vis_mask = (vis_u < vis_thresh) | (vis_f < vis_thresh)

    elapsed_s = time.perf_counter() - t0
    return {
        "summary": {
            "frames": int(N),
            "elapsed_seconds": round(elapsed_s, 3),
            "solver_success": bool(res.success),
            "solver_nfev": int(res.nfev),
            "solver_cost": round(float(res.cost), 6),
            "L_upper_px": round(L_u_opt, 3),
            "L_forearm_px": round(L_f_opt, 3),
            "mean_2d_deg": round(float(np.mean(angles_2d)), 2),
            "mean_3d_deg": round(float(np.mean(angles_3d)), 2),
            "foreshortened_frames_count": int(np.sum(foreshortened_mask)),
            "foreshortened_pct": round(100.0 * float(np.mean(foreshortened_mask)), 1),
            "low_vis_frames_count": int(np.sum(low_vis_mask)),
            "camera_angle_warning": bool(np.mean(foreshortened_mask) > 0.20),
            "used_external_depth_prior": bool(prior_dz_E is not None or prior_dz_W is not None),
        },
        "elbow_deg": [round(float(a), 3) for a in angles_3d],
        "proj_2d_deg": [round(float(a), 3) for a in angles_2d],
        "foreshortened_frames": [int(i) for i in np.where(foreshortened_mask)[0]],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Option B: Standalone CPU-only monocular 3D pose solver with asymmetric depth tie-breaking"
    )
    parser.add_argument("tracks_npz", help="Path to (N, 2, 16, 7) tracks NPZ")
    parser.add_argument("--person-idx", type=int, default=0)
    parser.add_argument("--arm", choices=["right", "left", "both"], default="both")
    parser.add_argument("--prior-z-npy", default=None, help="Optional (N, 2) array of [dz_E, dz_W] depth priors")
    parser.add_argument("--vis-thresh", type=float, default=0.65)
    parser.add_argument("--foreshorten-thresh", type=float, default=0.55)
    parser.add_argument("--out-json", default="ergo_monocular_3d_results.json")
    args = parser.parse_args()

    data = np.load(args.tracks_npz)
    arr = data["tracks"] if "tracks" in data else data[data.files[0]]
    if arr.ndim != 4 or arr.shape[2] < 6 or arr.shape[3] < 7:
        raise ValueError(f"Expected shape (N, 2, 16, 7), got {arr.shape}")

    prior_dz_E, prior_dz_W = None, None
    if args.prior_z_npy:
        pz = np.load(args.prior_z_npy)
        if pz.ndim == 2 and pz.shape[1] >= 2:
            prior_dz_E, prior_dz_W = pz[:, 0].astype(np.float64), pz[:, 1].astype(np.float64)

    sides = ["left", "right"] if args.arm == "both" else [args.arm]
    output = {"input_npz": args.tracks_npz, "person_idx": args.person_idx}

    for side in sides:
        s_idx, e_idx, w_idx = ARM_SLOTS[side]
        p = args.person_idx
        res = solve_arm_asymmetric(
            arr[:, p, s_idx, :2].astype(np.float64),
            arr[:, p, e_idx, :2].astype(np.float64),
            arr[:, p, w_idx, :2].astype(np.float64),
            arr[:, p, s_idx, 6].astype(np.float64),
            arr[:, p, e_idx, 6].astype(np.float64),
            arr[:, p, w_idx, 6].astype(np.float64),
            prior_dz_E=prior_dz_E,
            prior_dz_W=prior_dz_W,
            vis_thresh=args.vis_thresh,
            foreshorten_ratio_warn=args.foreshorten_thresh,
        )
        output[f"{side}_arm"] = res

    Path(args.out_json).write_text(json.dumps(output, indent=2), encoding="utf-8")
    compact = {s: output[f"{s}_arm"]["summary"] for s in sides}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()

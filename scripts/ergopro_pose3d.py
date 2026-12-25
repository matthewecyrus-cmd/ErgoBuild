#!/usr/bin/env python3
"""
ergopro_pose3d.py
Standalone CPU-only 3D Pose & Ergonomics Engine (NumPy + SciPy only, zero GPU).

Directly solves the single-camera foreshortening / mirror-basin problem by
combining:
  1. Constant-bone-length kinematic lifting with hard lower bounds
     (L_u >= max(d2d_u), L_f >= max(d2d_f)) and feasible initialization.
  2. Asymmetric temporal depth-sign Viterbi / dynamic-programming tracker
     (or optional external Z-sign prior) so the elbow does NOT collapse into
     a symmetric mirror basin on foreshortened views like cam 0.
  3. Sparse-Jacobian trust-region refinement (7*N - 2 residuals) for smooth,
     physically valid 3D trajectories on CPU in ~1 second.
  4. Built-in 0.65 visibility gating and foreshortening risk warnings.
  5. Direct RULA/REBA upper-limb angle extraction + optional COMFI CSV scoring.

Input tracks NPZ: shape (N, 2, 16, 7)
  - Columns 0, 1: pixel (x, y)
  - Column 6: visibility score
  - Slots: 0=L_shoulder, 1=R_shoulder, 2=L_elbow, 3=R_elbow, 4=L_wrist, 5=R_wrist
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ARM_SLOTS = {
    "left": (0, 2, 4),
    "right": (1, 3, 5),
}


def compute_flexion_deg(S: np.ndarray, E: np.ndarray, W: np.ndarray) -> np.ndarray:
    u = E - S
    v = W - E
    cos_t = np.sum(u * v, axis=-1) / np.clip(
        np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-8, None
    )
    return np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))


def rula_lower_arm_score(flex_deg: float) -> int:
    if 60.0 <= flex_deg <= 100.0:
        return 1
    return 2


def build_sparsity_7n(N: int) -> lil_matrix:
    """
    x layout (2 + 2*N): [L_u, L_f, dz_E[0..N-1], dz_W[0..N-1]]
    r layout (7*N - 2):
      [0     : N]      r_len_u   -> L_u, dz_E[t]
      [N     : 2*N]    r_len_f   -> L_f, dz_W[t]
      [2*N   : 3*N-1]  r_sm_E    -> L_u, dz_E[t], dz_E[t+1]
      [3*N-1 : 4*N-2]  r_sm_W    -> L_f, dz_W[t], dz_W[t+1]
      [4*N-2 : 5*N-2]  r_hinge   -> dz_E[t], dz_W[t]
      [5*N-2 : 6*N-2]  r_prior_E -> L_u, dz_E[t]
      [6*N-2 : 7*N-2]  r_prior_W -> L_f, dz_W[t]
    """
    S = lil_matrix((7 * N - 2, 2 + 2 * N), dtype=int)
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


def solve_sign_sequence_viterbi(
    d2d_u: np.ndarray,
    d2d_f: np.ndarray,
    L_u: float,
    L_f: float,
    u_xy: np.ndarray,
    v_xy: np.ndarray,
    prior_dz_E: np.ndarray | None = None,
    prior_dz_W: np.ndarray | None = None,
    switch_penalty: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Discrete dynamic-programming solver over the 4 sign combinations
    (sE, sW) in {(+1,-1), (+1,+1), (-1,+1), (-1,-1)} per frame.
    Breaks the continuous mirror-basin symmetry BEFORE TRF refinement.
    """
    N = len(d2d_u)
    states = np.array([[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]])
    n_states = 4

    mag_E = np.sqrt(np.maximum(0.0, L_u**2 - d2d_u**2))
    mag_W = np.sqrt(np.maximum(0.0, L_f**2 - d2d_f**2))

    # Unary cost per (frame, state)
    cost = np.zeros((N, n_states), dtype=np.float64)
    for k, (sE, sW) in enumerate(states):
        dz_E = sE * mag_E
        dz_W = sW * mag_W

        # Anatomical elbow flexion preference: penalize hyperextension (<0) / extreme (>150 deg)
        dot_uv = u_xy[:, 0] * v_xy[:, 0] + u_xy[:, 1] * v_xy[:, 1] + dz_E * dz_W
        cos_t = dot_uv / np.clip(L_u * L_f, 1e-8, None)
        flex_deg = np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))
        cost[:, k] += 0.5 * np.maximum(0.0, flex_deg - 150.0) ** 2

        # Soft tie-breaker: external Z prior if provided, else slight forward-elbow / back-wrist bias
        if prior_dz_E is not None:
            cost[:, k] += np.where(np.sign(prior_dz_E) == sE, 0.0, 1.5)
        else:
            cost[:, k] += 0.25 if sE < 0 else 0.0

        if prior_dz_W is not None:
            cost[:, k] += np.where(np.sign(prior_dz_W) == sW, 0.0, 1.5)
        else:
            cost[:, k] += 0.25 if sW > 0 else 0.0

    # Viterbi forward pass
    dp = np.zeros((N, n_states), dtype=np.float64)
    back = np.zeros((N, n_states), dtype=int)
    dp[0] = cost[0]

    for t in range(1, N):
        for k in range(n_states):
            trans = np.array([
                switch_penalty * np.sum(states[j] != states[k])
                for j in range(n_states)
            ])
            scores = dp[t - 1] + trans
            best_prev = int(np.argmin(scores))
            dp[t, k] = scores[best_prev] + cost[t, k]
            back[t, k] = best_prev

    # Backtrack
    path = np.zeros(N, dtype=int)
    path[-1] = int(np.argmin(dp[-1]))
    for t in range(N - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]

    chosen = states[path]
    return chosen[:, 0], chosen[:, 1]


def solve_arm_3d(
    S_xy: np.ndarray,
    E_xy: np.ndarray,
    W_xy: np.ndarray,
    S_vis: np.ndarray,
    E_vis: np.ndarray,
    W_vis: np.ndarray,
    prior_dz_E: np.ndarray | None = None,
    prior_dz_W: np.ndarray | None = None,
    vis_thresh: float = 0.65,
    foreshorten_thresh: float = 0.72,
    w_len: float = 10.0,
    w_smooth: float = 2.5,
    w_hinge: float = 6.0,
    w_prior: float = 0.22,
    max_flex_deg: float = 150.0,
    max_nfev: int = 200,
) -> dict:
    t0 = time.perf_counter()
    N = S_xy.shape[0]

    vis_u = np.sqrt(np.clip(S_vis * E_vis, 0.0, 1.0))
    vis_f = np.sqrt(np.clip(E_vis * W_vis, 0.0, 1.0))
    gate_u = np.where(vis_u >= vis_thresh, vis_u, 0.05 * vis_u)
    gate_f = np.where(vis_f >= vis_thresh, vis_f, 0.05 * vis_f)

    d2d_u = np.linalg.norm(E_xy - S_xy, axis=1)
    d2d_f = np.linalg.norm(W_xy - E_xy, axis=1)
    u_xy = E_xy - S_xy
    v_xy = W_xy - E_xy

    lb_u = float(np.max(d2d_u))
    lb_f = float(np.max(d2d_f))
    L_u_init = max(lb_u * 1.001, float(np.percentile(d2d_u, 98)) * 1.02)
    L_f_init = max(lb_f * 1.001, float(np.percentile(d2d_f, 98)) * 1.02)

    # Step 1: Discrete Viterbi depth-sign initialization (breaks mirror basin)
    sE, sW = solve_sign_sequence_viterbi(
        d2d_u, d2d_f, L_u_init, L_f_init, u_xy, v_xy,
        prior_dz_E=prior_dz_E, prior_dz_W=prior_dz_W,
    )
    mag_E = np.sqrt(np.maximum(0.0, L_u_init**2 - d2d_u**2))
    mag_W = np.sqrt(np.maximum(0.0, L_f_init**2 - d2d_f**2))

    target_E = prior_dz_E if prior_dz_E is not None else sE * mag_E
    target_W = prior_dz_W if prior_dz_W is not None else sW * mag_W

    x0 = np.concatenate(([L_u_init, L_f_init], sE * mag_E, sW * mag_W))
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0] = lb_u
    lb[1] = lb_f

    sparsity = build_sparsity_7n(N)
    max_cos = np.cos(np.radians(max_flex_deg))

    boost_E = np.where((d2d_u / max(L_u_init, 1e-6)) < foreshorten_thresh, 2.5, 1.0)
    boost_W = np.where((d2d_f / max(L_f_init, 1e-6)) < foreshorten_thresh, 2.5, 1.0)

    # Step 2: Sparse-Jacobian TRF continuous refinement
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

        r_prior_E = w_prior * boost_E * (dz_E - target_E) / max(L_u, 1.0)
        r_prior_W = w_prior * boost_W * (dz_W - target_W) / max(L_f, 1.0)
        return np.concatenate((r_len_u, r_len_f, r_sm_E, r_sm_W, r_hinge, r_prior_E, r_prior_W))

    res = least_squares(
        residuals, x0, bounds=(lb, ub), jac_sparsity=sparsity, method="trf", max_nfev=max_nfev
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

    ratio_u = d2d_u / max(L_u_opt, 1e-6)
    ratio_f = d2d_f / max(L_f_opt, 1e-6)
    foreshortened = (ratio_u < foreshorten_thresh) | (ratio_f < foreshorten_thresh)
    rula_scores = [rula_lower_arm_score(float(a)) for a in angles_3d]

    return {
        "summary": {
            "frames": int(N),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
            "solver_success": bool(res.success),
            "solver_nfev": int(res.nfev),
            "solver_cost": round(float(res.cost), 6),
            "L_upper_px": round(L_u_opt, 3),
            "L_forearm_px": round(L_f_opt, 3),
            "mean_2d_deg": round(float(np.mean(angles_2d)), 2),
            "mean_3d_deg": round(float(np.mean(angles_3d)), 2),
            "mean_rula_lower_arm": round(float(np.mean(rula_scores)), 2),
            "min_d2d_L_upper": round(float(np.min(ratio_u)), 4),
            "min_d2d_L_forearm": round(float(np.min(ratio_f)), 4),
            "foreshortened_pct": round(100.0 * float(np.mean(foreshortened)), 1),
            "camera_angle_warning": bool(np.mean(foreshortened) > 0.20),
        },
        "elbow_deg": [round(float(a), 3) for a in angles_3d],
        "proj_2d_deg": [round(float(a), 3) for a in angles_2d],
        "rula_lower_arm": rula_scores,
        "foreshortened_frames": [int(i) for i in np.where(foreshortened)[0]],
    }


def score_against_csv(pred_deg: np.ndarray, csv_path: str) -> dict:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = next(
        (c for c in ("rightElbow_deg", "rightElbow", "ref_angle_deg", "elbow_flexion_deg") if c in rows[0]),
        None,
    )
    if col is None:
        raise ValueError(f"No angle column found in {csv_path}")
    ref = np.array([float(r[col]) for r in rows], dtype=np.float64)
    n = min(len(pred_deg), len(ref))
    err = pred_deg[:n] - ref[:n]
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    p90 = float(np.percentile(abs_err, 90))
    return {
        "frames_scored": int(n),
        "mae_deg": round(mae, 3),
        "p90_deg": round(p90, 3),
        "mean_signed_error_deg": round(float(np.mean(err)), 3),
        "gate_pass": bool(mae <= 5.0 and p90 <= 10.0),
    }


def main():
    parser = argparse.ArgumentParser(description="ErgoPro standalone CPU-only 3D pose & ergonomics solver")
    parser.add_argument("tracks_npz", help="Path to (N, 2, 16, 7) tracks NPZ")
    parser.add_argument("--person-idx", type=int, default=0)
    parser.add_argument("--arm", choices=["right", "left", "both"], default="both")
    parser.add_argument("--prior-z-npy", default=None, help="Optional (N, 2) [dz_E, dz_W] depth prior")
    parser.add_argument("--reference-csv", default=None, help="Optional COMFI reference CSV for scoring")
    parser.add_argument("--out-json", default="ergopro_pose3d_results.json")
    args = parser.parse_args()

    data = np.load(args.tracks_npz)
    arr = data["tracks"] if "tracks" in data else data[data.files[0]]
    p = args.person_idx

    prior_dz_E, prior_dz_W = None, None
    if args.prior_z_npy:
        pz = np.load(args.prior_z_npy)
        if pz.ndim == 2 and pz.shape[1] >= 2:
            prior_dz_E, prior_dz_W = pz[:, 0].astype(np.float64), pz[:, 1].astype(np.float64)

    sides = ["left", "right"] if args.arm == "both" else [args.arm]
    out = {"input_npz": args.tracks_npz, "person_idx": p}

    for side in sides:
        s_i, e_i, w_i = ARM_SLOTS[side]
        out[f"{side}_arm"] = solve_arm_3d(
            arr[:, p, s_i, :2].astype(np.float64),
            arr[:, p, e_i, :2].astype(np.float64),
            arr[:, p, w_i, :2].astype(np.float64),
            arr[:, p, s_i, 6].astype(np.float64),
            arr[:, p, e_i, 6].astype(np.float64),
            arr[:, p, w_i, 6].astype(np.float64),
            prior_dz_E=prior_dz_E,
            prior_dz_W=prior_dz_W,
        )

    if args.reference_csv and "right_arm" in out:
        out["benchmark_right"] = score_against_csv(
            np.array(out["right_arm"]["elbow_deg"], dtype=np.float64),
            args.reference_csv,
        )

    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    summary = {s: out[f"{s}_arm"]["summary"] for s in sides}
    if "benchmark_right" in out:
        summary["benchmark_right"] = out["benchmark_right"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

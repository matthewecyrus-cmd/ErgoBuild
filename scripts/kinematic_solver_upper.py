#!/usr/bin/env python3
"""
kinematic_solver_upper.py (v2 - patched)
CPU-only bilateral arm sparse-Jacobian kinematic solver.

Fixes applied:
  1. Infeasibility fix: L_init = max(lb * 1.001, percentile(d2d, 98) * 1.02)
  2. L2 depth regularization: 7*N - 2 residuals (matches sparsity pattern exactly)
     Residual layout:
       [0     : N]      r_len_u  -> depends on L_u, dz_E[t]
       [N     : 2*N]    r_len_f  -> depends on L_f, dz_W[t]
       [2*N   : 3*N-1]  r_sm_E   -> depends on L_u, dz_E[t], dz_E[t+1]
       [3*N-1 : 4*N-2]  r_sm_W   -> depends on L_f, dz_W[t], dz_W[t+1]
       [4*N-2 : 5*N-2]  r_hinge  -> depends on dz_E[t], dz_W[t]
       [5*N-2 : 6*N-2]  r_reg_E  -> depends on L_u, dz_E[t]
       [6*N-2 : 7*N-2]  r_reg_W  -> depends on L_f, dz_W[t]
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def compute_flexion_deg(S: np.ndarray, E: np.ndarray, W: np.ndarray) -> np.ndarray:
    u = E - S
    v = W - E
    u_norm = np.linalg.norm(u, axis=-1)
    v_norm = np.linalg.norm(v, axis=-1)
    cos_t = np.sum(u * v, axis=-1) / np.clip(u_norm * v_norm, 1e-8, None)
    return np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))


def build_sparsity_7n(N: int) -> lil_matrix:
    n_vars = 2 + 2 * N
    n_res = 7 * N - 2
    S = lil_matrix((n_res, n_vars), dtype=int)

    for t in range(N):
        # r_len_u[t]
        S[t, [0, 2 + t]] = 1
        # r_len_f[t]
        S[N + t, [1, 2 + N + t]] = 1
        # r_hinge[t]
        S[4 * N - 2 + t, [2 + t, 2 + N + t]] = 1
        # r_reg_E[t] (L2 depth regularization)
        S[5 * N - 2 + t, [0, 2 + t]] = 1
        # r_reg_W[t] (L2 depth regularization)
        S[6 * N - 2 + t, [1, 2 + N + t]] = 1

    for t in range(N - 1):
        # r_sm_E[t]
        S[2 * N + t, [0, 2 + t, 2 + t + 1]] = 1
        # r_sm_W[t]
        S[3 * N - 1 + t, [1, 2 + N + t, 2 + N + t + 1]] = 1

    return S


def solve_arm_side(
    S_xy: np.ndarray,
    E_xy: np.ndarray,
    W_xy: np.ndarray,
    vis_u: np.ndarray,
    vis_f: np.ndarray,
    w_len: float = 10.0,
    w_smooth: float = 2.5,
    w_hinge: float = 6.0,
    w_reg: float = 0.2,
    max_flex_deg: float = 150.0,
    max_nfev: int = 200,
) -> dict:
    N = S_xy.shape[0]
    d2d_u = np.linalg.norm(E_xy - S_xy, axis=1)
    d2d_f = np.linalg.norm(W_xy - E_xy, axis=1)

    lb_u = float(np.max(d2d_u))
    lb_f = float(np.max(d2d_f))
    L_u_init = max(lb_u * 1.001, float(np.percentile(d2d_u, 98)) * 1.02)
    L_f_init = max(lb_f * 1.001, float(np.percentile(d2d_f, 98)) * 1.02)

    x0 = np.concatenate((
        [L_u_init, L_f_init],
        np.sqrt(np.maximum(0.0, L_u_init**2 - d2d_u**2)),
        -np.sqrt(np.maximum(0.0, L_f_init**2 - d2d_f**2)),
    ))
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0] = lb_u
    lb[1] = lb_f

    sparsity = build_sparsity_7n(N)
    u_xy = E_xy - S_xy
    v_xy = W_xy - E_xy
    max_cos = np.cos(np.radians(max_flex_deg))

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
        cos_t = dot_uv / np.clip(u_len * f_len, 1e-8, None)
        r_hinge = w_hinge * (np.maximum(0.0, max_cos - cos_t) + np.maximum(0.0, cos_t - 1.0))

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
    dz_E = res.x[2 : 2 + N]
    dz_W = res.x[2 + N : 2 + 2 * N]
    S_3d = np.column_stack((S_xy, np.zeros(N)))
    E_3d = np.column_stack((E_xy, dz_E))
    W_3d = np.column_stack((W_xy, dz_E + dz_W))
    angles = compute_flexion_deg(S_3d, E_3d, W_3d)
    return {
        "success": bool(res.success),
        "nfev": int(res.nfev),
        "cost": round(float(res.cost), 6),
        "L_upper_px": round(float(res.x[0]), 3),
        "L_forearm_px": round(float(res.x[1]), 3),
        "mean_elbow_deg": round(float(np.mean(angles)), 2),
        "elbow_deg": [round(float(a), 3) for a in angles],
    }


def main():
    parser = argparse.ArgumentParser(description="Bilateral upper-body kinematic solver (7*N-2 sparse)")
    parser.add_argument("tracks_npz", help="Path to (N, 2, 16, 7) tracks NPZ")
    parser.add_argument("--person-idx", type=int, default=0)
    parser.add_argument("--out-json", default="bilateral_upper_results.json")
    args = parser.parse_args()

    data = np.load(args.tracks_npz)
    arr = data["tracks"] if "tracks" in data else data[data.files[0]]
    p = args.person_idx

    left = solve_arm_side(
        arr[:, p, 0, :2], arr[:, p, 2, :2], arr[:, p, 4, :2],
        np.sqrt(np.clip(arr[:, p, 0, 6] * arr[:, p, 2, 6], 0.0, 1.0)),
        np.sqrt(np.clip(arr[:, p, 2, 6] * arr[:, p, 4, 6], 0.0, 1.0)),
    )
    right = solve_arm_side(
        arr[:, p, 1, :2], arr[:, p, 3, :2], arr[:, p, 5, :2],
        np.sqrt(np.clip(arr[:, p, 1, 6] * arr[:, p, 3, 6], 0.0, 1.0)),
        np.sqrt(np.clip(arr[:, p, 3, 6] * arr[:, p, 5, 6], 0.0, 1.0)),
    )

    out = {"left_arm": left, "right_arm": right}
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "left_summary": {k: v for k, v in left.items() if k != "elbow_deg"},
        "right_summary": {k: v for k, v in right.items() if k != "elbow_deg"},
    }, indent=2))


if __name__ == "__main__":
    main()

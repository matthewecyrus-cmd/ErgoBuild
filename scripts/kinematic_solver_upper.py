#!/usr/bin/env python3
"""
kinematic_solver_upper.py
CPU-only bilateral arm sparse-Jacobian kinematic solver extension.

Extends the (N, 2, 16, 7) slot layout:
  - Slots 0, 1: left_shoulder, right_shoulder
  - Slots 2, 3: left_elbow, right_elbow
  - Slots 4, 5: left_wrist, right_wrist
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


def solve_arm_side(S_xy: np.ndarray, E_xy: np.ndarray, W_xy: np.ndarray, vis_u: np.ndarray, vis_f: np.ndarray) -> dict:
    N = S_xy.shape[0]
    d2d_u = np.linalg.norm(E_xy - S_xy, axis=1)
    d2d_f = np.linalg.norm(W_xy - E_xy, axis=1)

    n_vars = 2 + 2 * N
    n_res = 7 * N - 2
    sparsity = lil_matrix((n_res, n_vars), dtype=int)
    for t in range(N):
        sparsity[t, 0] = 1
        sparsity[t, 2 + t] = 1
        sparsity[N + t, 1] = 1
        sparsity[N + t, 2 + N + t] = 1
        sparsity[4 * N - 2 + t, 2 + t] = 1
        sparsity[4 * N - 2 + t, 2 + N + t] = 1
        # L2 depth regularization
        sparsity[5 * N - 2 + t, 2 + t] = 1
        sparsity[6 * N - 2 + t, 2 + N + t] = 1
    for t in range(N - 1):
        sparsity[2 * N + t, [0, 2 + t, 2 + t + 1]] = 1
        sparsity[3 * N - 1 + t, [1, 2 + N + t, 2 + N + t + 1]] = 1

    # Lower bounds: 3D bone length must >= longest 2D projection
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

    u_xy = E_xy - S_xy
    v_xy = W_xy - E_xy
    max_cos = np.cos(np.radians(150.0))

    def residuals(x):
        L_u, L_f = x[0], x[1]
        dz_E = x[2 : 2 + N]
        dz_W = x[2 + N : 2 + 2 * N]
        u_len = np.sqrt(d2d_u**2 + dz_E**2 + 1e-8)
        f_len = np.sqrt(d2d_f**2 + dz_W**2 + 1e-8)
        r_len_u = 10.0 * vis_u * (u_len - L_u) / max(L_u, 1.0)
        r_len_f = 10.0 * vis_f * (f_len - L_f) / max(L_f, 1.0)
        r_sm_E = 2.5 * np.diff(dz_E) / max(L_u, 1.0)
        r_sm_W = 2.5 * np.diff(dz_W) / max(L_f, 1.0)
        dot_uv = u_xy[:, 0] * v_xy[:, 0] + u_xy[:, 1] * v_xy[:, 1] + dz_E * dz_W
        cos_t = dot_uv / np.clip(u_len * f_len, 1e-8, None)
        r_hinge = 6.0 * (np.maximum(0.0, max_cos - cos_t) + np.maximum(0.0, cos_t - 1.0))
        r_reg_E = 0.5 * dz_E / max(L_u, 1.0)
        r_reg_W = 0.5 * dz_W / max(L_f, 1.0)
        return np.concatenate((r_len_u, r_len_f, r_sm_E, r_sm_W, r_hinge, r_reg_E, r_reg_W))

    res = least_squares(residuals, x0, bounds=(lb, ub), jac_sparsity=sparsity, method="trf", max_nfev=200)
    dz_E = res.x[2 : 2 + N]
    dz_W = res.x[2 + N : 2 + 2 * N]
    S_3d = np.column_stack((S_xy, np.zeros(N)))
    E_3d = np.column_stack((E_xy, dz_E))
    W_3d = np.column_stack((W_xy, dz_E + dz_W))
    angles = compute_flexion_deg(S_3d, E_3d, W_3d)
    return {
        "L_upper_px": round(float(res.x[0]), 3),
        "L_forearm_px": round(float(res.x[1]), 3),
        "mean_elbow_deg": round(float(np.mean(angles)), 2),
        "elbow_deg": [round(float(a), 3) for a in angles],
    }


def main():
    parser = argparse.ArgumentParser(description="Bilateral upper-body kinematic solver")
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
    print(json.dumps({"left_summary": {k: v for k, v in left.items() if k != "elbow_deg"},
                      "right_summary": {k: v for k, v in right.items() if k != "elbow_deg"}}, indent=2))


if __name__ == "__main__":
    main()

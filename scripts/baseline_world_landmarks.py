#!/usr/bin/env python3
"""
baseline_world_landmarks.py
Benchmark raw MediaPipe world_landmarks 3D elbow angles directly against COMFI.

No solver, no Viterbi, no fixed-length lifting — just MediaPipe's own 3D
world-coordinate vectors, run through a standard 3-point angle computation.

This establishes the FLOOR: how good (or bad) MediaPipe's depth estimation
already is, before any post-processing. If raw world-landmark angles are
already within striking distance of COMFI, the solver adds marginal value.
If they're way off, the solver's ceiling is bounded by the quality of its
depth prior.

Input tracks NPZ: shape (N, 2, 16, 7)
  - Columns 0, 1: pixel (x, y)
  - Columns 3, 4, 5: world (x, y, z)
  - Column 6: visibility score
  - Slots: 0=L_shoulder, 1=R_shoulder, 2=L_elbow, 3=R_elbow,
           4=L_wrist, 5=R_wrist

Usage:
  python baseline_world_landmarks.py <tracks_npz> [--reference-csv <csv>] [--out-json <json>]
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARM_SLOTS = {
    "left": (0, 2, 4),
    "right": (1, 3, 5),
}


def compute_flexion_deg(S: np.ndarray, E: np.ndarray, W: np.ndarray) -> np.ndarray:
    """3-point angle in degrees. Works for any dimensionality (2D or 3D)."""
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


def score_against_csv(pred_deg: np.ndarray, csv_path: str) -> dict:
    """Frame-level MAE, P90, signed error, and RULA band agreement vs COMFI."""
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
    pred_n, ref_n = pred_deg[:n], ref[:n]
    err = pred_n - ref_n
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    p90 = float(np.percentile(abs_err, 90))

    # RULA band agreement
    pred_rula = np.array([rula_lower_arm_score(float(a)) for a in pred_n])
    ref_rula = np.array([rula_lower_arm_score(float(a)) for a in ref_n])
    band_agreement = float(np.mean(pred_rula == ref_rula))

    return {
        "frames_scored": int(n),
        "mae_deg": round(mae, 3),
        "p90_deg": round(p90, 3),
        "mean_signed_error_deg": round(float(np.mean(err)), 3),
        "std_error_deg": round(float(np.std(err)), 3),
        "band_agreement": round(band_agreement, 4),
        "gate_pass_mae7_p90_15": bool(mae <= 7.0 and p90 <= 15.0),
        "gate_pass_mae5_p90_10": bool(mae <= 5.0 and p90 <= 10.0),
    }


def analyze_depth_signs(world_3d: np.ndarray, px_2d: np.ndarray, side: str) -> dict:
    """Analyze how often MediaPipe's world Z gives elbow-behind-shoulder (depth sign)."""
    # S, E, W indices in the arm
    S_w, E_w, W_w = world_3d  # each (N, 3)
    dz_E = E_w[:, 2] - S_w[:, 2]  # elbow depth relative to shoulder
    dz_W = W_w[:, 2] - E_w[:, 2]  # wrist depth relative to elbow

    return {
        "elbow_forward_pct": round(100.0 * float(np.mean(dz_E > 0)), 1),
        "elbow_behind_pct": round(100.0 * float(np.mean(dz_E < 0)), 1),
        "wrist_forward_pct": round(100.0 * float(np.mean(dz_W > 0)), 1),
        "wrist_behind_pct": round(100.0 * float(np.mean(dz_W < 0)), 1),
        "mean_dz_elbow": round(float(np.mean(dz_E)), 4),
        "mean_dz_wrist": round(float(np.mean(dz_W)), 4),
        "std_dz_elbow": round(float(np.std(dz_E)), 4),
        "std_dz_wrist": round(float(np.std(dz_W)), 4),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark raw MediaPipe world_landmarks 3D angles against COMFI"
    )
    parser.add_argument("tracks_npz", help="Path to (N, 2, 16, 7) tracks NPZ")
    parser.add_argument("--person-idx", type=int, default=0)
    parser.add_argument("--arm", choices=["right", "left", "both"], default="both")
    parser.add_argument("--reference-csv", default=None, help="COMFI reference CSV for scoring")
    parser.add_argument("--out-json", default="baseline_world_results.json")
    args = parser.parse_args()

    data = np.load(args.tracks_npz)
    arr = data["tracks"] if "tracks" in data else data[data.files[0]]
    p = args.person_idx
    N = arr.shape[0]

    sides = ["left", "right"] if args.arm == "both" else [args.arm]
    out = {"input_npz": args.tracks_npz, "person_idx": p, "frames": N}

    for side in sides:
        s_i, e_i, w_i = ARM_SLOTS[side]

        # --- Raw world_landmarks 3D (columns 3, 4, 5) ---
        S_world = arr[:, p, s_i, 3:6].astype(np.float64)
        E_world = arr[:, p, e_i, 3:6].astype(np.float64)
        W_world = arr[:, p, w_i, 3:6].astype(np.float64)
        angles_world_3d = compute_flexion_deg(S_world, E_world, W_world)

        # --- Raw pixel 2D (columns 0, 1) ---
        S_px = arr[:, p, s_i, :2].astype(np.float64)
        E_px = arr[:, p, e_i, :2].astype(np.float64)
        W_px = arr[:, p, w_i, :2].astype(np.float64)
        angles_proj_2d = compute_flexion_deg(S_px, E_px, W_px)

        # --- Visibility ---
        vis = arr[:, p, [s_i, e_i, w_i], 6].astype(np.float64)
        min_vis = np.min(vis, axis=1)

        # --- Depth sign analysis ---
        depth_signs = analyze_depth_signs(
            (S_world, E_world, W_world),
            (S_px, E_px, W_px),
            side,
        )

        # --- RULA scores ---
        rula_world = [rula_lower_arm_score(float(a)) for a in angles_world_3d]
        rula_2d = [rula_lower_arm_score(float(a)) for a in angles_proj_2d]

        # --- d2d / world_bone_length ratios (foreshortening indicator) ---
        d2d_u = np.linalg.norm(E_px - S_px, axis=1)
        d2d_f = np.linalg.norm(W_px - E_px, axis=1)
        world_len_u = np.linalg.norm(E_world - S_world, axis=1)
        world_len_f = np.linalg.norm(W_world - E_world, axis=1)

        out[f"{side}_arm"] = {
            "summary": {
                "frames": int(N),
                "mean_world_3d_deg": round(float(np.mean(angles_world_3d)), 2),
                "std_world_3d_deg": round(float(np.std(angles_world_3d)), 2),
                "mean_proj_2d_deg": round(float(np.mean(angles_proj_2d)), 2),
                "std_proj_2d_deg": round(float(np.std(angles_proj_2d)), 2),
                "world_minus_2d_mean": round(float(np.mean(angles_world_3d - angles_proj_2d)), 2),
                "mean_rula_world": round(float(np.mean(rula_world)), 2),
                "mean_rula_2d": round(float(np.mean(rula_2d)), 2),
                "mean_min_visibility": round(float(np.mean(min_vis)), 3),
                "low_vis_pct": round(100.0 * float(np.mean(min_vis < 0.65)), 1),
                "mean_world_bone_upper": round(float(np.mean(world_len_u)), 4),
                "mean_world_bone_forearm": round(float(np.mean(world_len_f)), 4),
            },
            "depth_signs": depth_signs,
            "world_3d_deg": [round(float(a), 3) for a in angles_world_3d],
            "proj_2d_deg": [round(float(a), 3) for a in angles_proj_2d],
            "rula_world": rula_world,
            "rula_2d": rula_2d,
        }

    # --- Benchmark against COMFI reference ---
    if args.reference_csv and "right_arm" in out:
        world_angles = np.array(out["right_arm"]["world_3d_deg"], dtype=np.float64)
        proj_angles = np.array(out["right_arm"]["proj_2d_deg"], dtype=np.float64)
        out["benchmark_world_3d"] = score_against_csv(world_angles, args.reference_csv)
        out["benchmark_proj_2d"] = score_against_csv(proj_angles, args.reference_csv)

    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print summary
    print("=" * 60)
    print("RAW MEDIAPIPE WORLD_LANDMARKS BASELINE")
    print("=" * 60)
    for side in sides:
        arm = out[f"{side}_arm"]
        s = arm["summary"]
        d = arm["depth_signs"]
        print(f"\n--- {side.upper()} ARM ---")
        print(f"  World 3D mean: {s['mean_world_3d_deg']}° ± {s['std_world_3d_deg']}°")
        print(f"  Proj 2D mean:  {s['mean_proj_2d_deg']}° ± {s['std_proj_2d_deg']}°")
        print(f"  World - 2D:    {s['world_minus_2d_mean']}° (depth contribution)")
        print(f"  RULA world:    {s['mean_rula_world']}  |  RULA 2D: {s['mean_rula_2d']}")
        print(f"  Elbow depth:   {d['elbow_forward_pct']}% forward, {d['elbow_behind_pct']}% behind")
        print(f"  Wrist depth:   {d['wrist_forward_pct']}% forward, {d['wrist_behind_pct']}% behind")
        print(f"  Visibility:    {s['mean_min_visibility']} mean (< 0.65: {s['low_vis_pct']}%)")

    if "benchmark_world_3d" in out:
        bw = out["benchmark_world_3d"]
        bp = out["benchmark_proj_2d"]
        print(f"\n--- COMFI BENCHMARK (right arm) ---")
        print(f"  World 3D:  MAE={bw['mae_deg']}°  P90={bw['p90_deg']}°  "
              f"signed={bw['mean_signed_error_deg']}°  band={bw['band_agreement']:.1%}  "
              f"pass(7/15)={bw['gate_pass_mae7_p90_15']}  pass(5/10)={bw['gate_pass_mae5_p90_10']}")
        print(f"  Proj 2D:   MAE={bp['mae_deg']}°  P90={bp['p90_deg']}°  "
              f"signed={bp['mean_signed_error_deg']}°  band={bp['band_agreement']:.1%}  "
              f"pass(7/15)={bp['gate_pass_mae7_p90_15']}  pass(5/10)={bp['gate_pass_mae5_p90_10']}")


if __name__ == "__main__":
    main()

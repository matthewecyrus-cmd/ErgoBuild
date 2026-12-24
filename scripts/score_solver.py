#!/usr/bin/env python3
"""
score_solver.py
Automated benchmark scorer & comparison harness for temporal_arm_solver_v2.py.

Takes:
  1. Solver output JSON (e.g., temporal_arm_v2_results.json)
  2. Aligned COMFI reference CSV containing right-elbow 3D joint centers or
     precomputed right-elbow flexion angles.

Outputs:
  - Full-clip metrics: MAE, P90, mean signed error, signed-error SD,
    bias-removed MAE/P90, Pearson correlation (r).
  - Key-frame audit table (e.g., 0, 344, 688) comparing Solver v2 vs COMFI truth
    (and 2D projection if present in solver JSON).
  - Pass/fail gate check against MAE <= 5.0 deg and P90 <= 10.0 deg.
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def compute_flexion_deg(S: np.ndarray, E: np.ndarray, W: np.ndarray) -> np.ndarray:
    u = E - S
    v = W - E
    u_norm = np.linalg.norm(u, axis=-1)
    v_norm = np.linalg.norm(v, axis=-1)
    cos_t = np.sum(u * v, axis=-1) / np.clip(u_norm * v_norm, 1e-8, None)
    return np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))


def load_reference_angles(csv_path: str, angle_col: str | None = None) -> np.ndarray:
    """
    Load reference right-elbow flexion angles from an aligned CSV.
    Supports either:
      - A precomputed angle column (--angle-col or auto-detected 'rightElbow'/'ref_angle_deg'), OR
      - 3D joint coordinate columns (rightShoulder/Elbow/Wrist _x,_y,_z).
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty reference CSV: {csv_path}")

    headers = list(rows[0].keys())

    # 1. Precomputed angle column
    candidates = [angle_col] if angle_col else [
        "rightElbow_deg", "rightElbow", "ref_angle_deg", "elbow_flexion_deg"
    ]
    for col in candidates:
        if col and col in headers:
            return np.array([float(r[col]) for r in rows], dtype=np.float64)

    # 2. 3D coordinate triplet fallback
    def find_triplet(prefix: str):
        for sep in ("_", ".", ""):
            cols = [f"{prefix}{sep}{ax}" for ax in ("x", "y", "z")]
            if all(c in headers for c in cols):
                return np.array([[float(r[c]) for c in cols] for r in rows], dtype=np.float64)
        return None

    S = find_triplet("rightShoulder") or find_triplet("RShoulder")
    E = find_triplet("rightElbow") or find_triplet("RElbow")
    W = find_triplet("rightWrist") or find_triplet("RWrist")
    if S is not None and E is not None and W is not None:
        return compute_flexion_deg(S, E, W)

    raise ValueError(
        f"Could not find angle column or right-arm 3D columns in {csv_path}. "
        f"Available headers: {headers[:15]}"
    )


def score_predictions(pred: np.ndarray, ref: np.ndarray):
    n = min(len(pred), len(ref))
    pred = pred[:n]
    ref = ref[:n]

    err = pred - ref
    abs_err = np.abs(err)
    mean_bias = float(np.mean(err))
    err_centered = err - mean_bias
    abs_centered = np.abs(err_centered)

    if np.std(pred) > 1e-8 and np.std(ref) > 1e-8:
        r = float(np.corrcoef(pred, ref)[0, 1])
    else:
        r = 0.0

    mae = float(np.mean(abs_err))
    p90 = float(np.percentile(abs_err, 90))
    mae_bias_removed = float(np.mean(abs_centered))
    p90_bias_removed = float(np.percentile(abs_centered, 90))

    return {
        "frames_scored": int(n),
        "mean_ref_deg": round(float(np.mean(ref)), 3),
        "mean_pred_deg": round(float(np.mean(pred)), 3),
        "mae_deg": round(mae, 3),
        "p90_deg": round(p90, 3),
        "mean_signed_error_deg": round(mean_bias, 3),
        "signed_error_sd_deg": round(float(np.std(err)), 3),
        "min_signed_error_deg": round(float(np.min(err)), 3),
        "max_signed_error_deg": round(float(np.max(err)), 3),
        "correlation_r": round(r, 3),
        "bias_removed_mae_deg": round(mae_bias_removed, 3),
        "bias_removed_p90_deg": round(p90_bias_removed, 3),
        "gate_mae_le_5": bool(mae <= 5.0),
        "gate_p90_le_10": bool(p90 <= 10.0),
        "gate_pass": bool(mae <= 5.0 and p90 <= 10.0),
    }


def main():
    parser = argparse.ArgumentParser(description="Score temporal_arm_solver_v2 against COMFI CSV")
    parser.add_argument("solver_json", help="Path to temporal_arm_v2_results.json")
    parser.add_argument("reference_csv", help="Path to aligned COMFI reference CSV")
    parser.add_argument("--angle-col", default=None, help="Optional explicit angle column name")
    parser.add_argument("--compare-frames", nargs="*", type=int, default=[0, 344, 688])
    parser.add_argument("--out-json", default="score_report.json")
    parser.add_argument("--out-md", default="score_summary.md")
    args = parser.parse_args()

    solver_data = json.loads(Path(args.solver_json).read_text(encoding="utf-8"))
    pred = np.array(solver_data["right_elbow_deg"], dtype=np.float64)
    ref = load_reference_angles(args.reference_csv, angle_col=args.angle_col)

    metrics = score_predictions(pred, ref)

    sample_audit = {}
    solver_samples = solver_data.get("sample_frames", {})
    for f in args.compare_frames:
        if 0 <= f < min(len(pred), len(ref)):
            sample_audit[str(f)] = {
                "ref_deg": round(float(ref[f]), 2),
                "pred_deg": round(float(pred[f]), 2),
                "error_deg": round(float(pred[f] - ref[f]), 2),
                "proj_2d_deg": solver_samples.get(str(f), {}).get("proj_2d_deg"),
            }

    report = {
        "solver_summary": solver_data.get("summary", {}),
        "metrics": metrics,
        "sample_frames": sample_audit,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compact Markdown summary for GitHub Actions job summary
    status = "PASS" if metrics["gate_pass"] else "FAIL"
    lines = [
        f"### Temporal Arm Solver v2 Score: **{status}**",
        "",
        "| Metric | Value | Target |",
        "| :--- | ---: | :--- |",
        f"| MAE | {metrics['mae_deg']}\u00b0 | <= 5.0\u00b0 |",
        f"| P90 | {metrics['p90_deg']}\u00b0 | <= 10.0\u00b0 |",
        f"| Correlation (r) | {metrics['correlation_r']} | > 0.80 |",
        f"| Mean Signed Error | {metrics['mean_signed_error_deg']}\u00b0 | ~0\u00b0 |",
        f"| Signed Error SD | {metrics['signed_error_sd_deg']}\u00b0 | low |",
        f"| Bias-Removed MAE / P90 | {metrics['bias_removed_mae_deg']}\u00b0 / {metrics['bias_removed_p90_deg']}\u00b0 | diagnostic |",
        "",
        "#### Key Frames",
        "| Frame | COMFI Ref | Solver v2 | Signed Error | 2D Proj |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for f, vals in sample_audit.items():
        p2d = f"{vals['proj_2d_deg']}\u00b0" if vals["proj_2d_deg"] is not None else "n/a"
        lines.append(
            f"| {f} | {vals['ref_deg']}\u00b0 | {vals['pred_deg']}\u00b0 | {vals['error_deg']:+.2f}\u00b0 | {p2d} |"
        )
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

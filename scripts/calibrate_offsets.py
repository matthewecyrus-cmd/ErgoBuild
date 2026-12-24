#!/usr/bin/env python3
"""
calibrate_offsets.py
Held-out calibration offset validator for COMFI vs. solver/model angles.

Computes per-recording mean signed offsets on a calibration split and evaluates
those locked offsets out-of-sample on held-out recordings (no data leakage).
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def load_angles_from_json_or_csv(path: str, json_key: str = "right_elbow_deg", csv_col: str = "ref_angle_deg") -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if json_key in data:
            return np.array(data[json_key], dtype=np.float64)
        if "right_elbow_deg" in data:
            return np.array(data["right_elbow_deg"], dtype=np.float64)
        raise KeyError(f"Key {json_key!r} not found in {path}")
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    col = csv_col if csv_col in rows[0] else next(
        (c for c in ("rightElbow_deg", "rightElbow", "ref_angle_deg", "elbow_flexion_deg") if c in rows[0]),
        None,
    )
    if col is None:
        raise ValueError(f"No angle column found in {path}")
    return np.array([float(r[col]) for r in rows], dtype=np.float64)


def metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    n = min(len(pred), len(ref))
    pred, ref = pred[:n], ref[:n]
    err = pred - ref
    abs_err = np.abs(err)
    r = float(np.corrcoef(pred, ref)[0, 1]) if np.std(pred) > 1e-8 and np.std(ref) > 1e-8 else 0.0
    return {
        "frames": int(n),
        "mae_deg": round(float(np.mean(abs_err)), 3),
        "p90_deg": round(float(np.percentile(abs_err, 90)), 3),
        "mean_signed_error_deg": round(float(np.mean(err)), 3),
        "signed_error_sd_deg": round(float(np.std(err)), 3),
        "correlation_r": round(r, 3),
        "gate_pass": bool(np.mean(abs_err) <= 5.0 and np.percentile(abs_err, 90) <= 10.0),
    }


def main():
    parser = argparse.ArgumentParser(description="Held-out offset calibration evaluator")
    parser.add_argument("--cal-pred", required=True, help="Calibration split prediction JSON/CSV")
    parser.add_argument("--cal-ref", required=True, help="Calibration split reference CSV")
    parser.add_argument("--val-pred", nargs="+", required=True, help="Held-out prediction JSON/CSV paths")
    parser.add_argument("--val-ref", nargs="+", required=True, help="Held-out reference CSV paths")
    parser.add_argument("--out-json", default="calibration_report.json")
    args = parser.parse_args()

    if len(args.val_pred) != len(args.val_ref):
        raise ValueError("--val-pred and --val-ref must have the same number of entries")

    cal_pred = load_angles_from_json_or_csv(args.cal_pred)
    cal_ref = load_angles_from_json_or_csv(args.cal_ref)
    n_cal = min(len(cal_pred), len(cal_ref))
    locked_offset = float(np.mean(cal_pred[:n_cal] - cal_ref[:n_cal]))

    val_results = []
    for vp, vr in zip(args.val_pred, args.val_ref):
        p = load_angles_from_json_or_csv(vp)
        r = load_angles_from_json_or_csv(vr)
        n = min(len(p), len(r))
        p, r = p[:n], r[:n]
        val_results.append({
            "recording": Path(vp).stem,
            "raw": metrics(p, r),
            "calibrated": metrics(p - locked_offset, r),
        })

    report = {
        "calibration_recording": Path(args.cal_pred).stem,
        "locked_offset_deg": round(locked_offset, 3),
        "calibration_raw": metrics(cal_pred, cal_ref),
        "held_out_evaluations": val_results,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

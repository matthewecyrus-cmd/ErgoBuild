#!/usr/bin/env python3
"""
plot_diagnostics.py
High-contrast white-background diagnostic angle-curve plotter for ErgoPro validation.
"""

import argparse
import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def load_ref(csv_path: str) -> np.ndarray:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    col = next(
        (c for c in ("rightElbow_deg", "rightElbow", "ref_angle_deg", "elbow_flexion_deg") if c in rows[0]),
        None,
    )
    if col is None:
        raise ValueError(f"No reference angle column found in {csv_path}")
    return np.array([float(r[col]) for r in rows], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Plot COMFI vs 2D vs Solver v2 flexion curves")
    parser.add_argument("solver_json", help="Path to temporal_arm_v2_results.json")
    parser.add_argument("reference_csv", help="Path to aligned COMFI reference CSV")
    parser.add_argument("--out-png", default="solver_diagnostics.png")
    parser.add_argument("--highlight-frames", nargs="*", type=int, default=[0, 344, 688])
    args = parser.parse_args()

    data = json.loads(Path(args.solver_json).read_text(encoding="utf-8"))
    pred = np.array(data["right_elbow_deg"], dtype=np.float64)
    ref = load_ref(args.reference_csv)
    n = min(len(pred), len(ref))
    pred, ref = pred[:n], ref[:n]
    frames = np.arange(n)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, dpi=150)
    fig.patch.set_facecolor("white")

    for ax in (ax1, ax2):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#D0D2D3", linestyle="--", linewidth=0.6)

    ax1.plot(frames, ref, label="COMFI Reference", color="#03555B", linewidth=2.0)
    ax1.plot(frames, pred, label="Solver v2 (3D)", color="#ED6B4D", linewidth=1.8)

    samples = data.get("sample_frames", {})
    proj_x, proj_y = [], []
    for f in args.highlight_frames:
        if 0 <= f < n:
            ax1.axvline(f, color="#D0D2D3", linestyle=":", linewidth=1.0)
            p2d = samples.get(str(f), {}).get("proj_2d_deg")
            if p2d is not None:
                proj_x.append(f)
                proj_y.append(float(p2d))
    if proj_x:
        ax1.scatter(proj_x, proj_y, color="#111111", zorder=5, label="2D Projection (key frames)")

    ax1.set_ylabel("Elbow Flexion (deg)")
    ax1.set_title("Temporal Arm Solver v2 vs. COMFI Reference")
    ax1.legend(loc="upper right", frameon=False)

    err = pred - ref
    ax2.plot(frames, err, color="#111111", linewidth=1.3, label="Signed Error (Pred - Ref)")
    ax2.axhline(0, color="#03555B", linewidth=0.9)
    ax2.fill_between(frames, -5.0, 5.0, color="#03555B", alpha=0.08, label="+/-5 deg target band")
    ax2.set_ylabel("Error (deg)")
    ax2.set_xlabel("Frame")
    ax2.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    fig.savefig(args.out_png, facecolor="white")
    print(f"Saved {args.out_png}")


if __name__ == "__main__":
    main()

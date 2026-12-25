# Personalized anatomical hybrid vs frozen winning estimator
Validation-only, CPU, no new models or cross-camera fusion. The user proposed confidence-gated blending and per-sequence length estimation. This experiment uses actual frozen blend elbow predictions (expanded knees unchanged), not the weaker raw detector. It evaluates fixed policies on the same four historical subjects (4509, 4612, 4665, 4687), 24 recordings, 10,072 native-ID/stride-4 aligned frame-views. Subject-level results are not an independent holdout, as the historical winners were previously selected using these recordings. New cohorts must be acquired for a release determination. Reference CSV checksums/counts and exact frozen prediction IDs are enforced.

## Methods
One sequence at a time: estimate upper/forearm lengths from median high-confidence non-extreme poses (15–140 degree raw flexion, confidence >= .65, >=20 anchors), reject unstable lengths using median absolute deviation, calculate endpoint law-of-cosines and parent-first projection independently. When both estimates are finite and agree within 15°, use linear confidence scaling up to .5. Two fixed angle policies: direct blend with mean geometric estimate, or add only the bounded difference between corrected and original raw angles (residual clamp ±20° before weighting) to the stronger frozen estimator. A separate optional category OR raises only the base risk category, preserves numerical angle, and never fills missing backbone. Thresholds are heuristic research settings, not calibrated clinical or release cutoffs. Confidence is not calibrated angle reliability. No parameter fitting to ground truth.

## Results
| Policy | Joint | MAE ° | P90 ° | Exact % | Elevated recall % | Elevated precision % | False elevated among reference-low % |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen | Left | 11.80 | 24.70 | 74.80 | 70.62 | 92.04 | 14.97 |
| Blend | Left | 12.45 | 26.65 | 72.08 | 75.67 | 83.47 | 36.71 |
| Residual | Left | 11.69 | 24.69 | 75.05 | 70.90 | 92.15 | 14.79 |
| Residual + OR | Left | 11.69 | 24.69 | 75.85 | 72.51 | 91.76 | 15.96 |
| Frozen | Right | 11.20 | 24.06 | 73.06 | 68.39 | 89.65 | 16.69 |
| Blend | Right | 11.36 | 24.52 | 73.51 | 72.40 | 86.55 | 23.76 |
| Residual | Right | 11.15 | 24.14 | 73.68 | 69.46 | 89.60 | 17.03 |
| Residual + OR | Right | 11.15 | 24.14 | 73.78 | 70.07 | 89.15 | 18.02 |

Residual is eligible on 6,014 left and 4,573 right frame-views; the rest remain frozen. Left aggregate regression passes, but subject 4509 and 4687 MAE regress slightly and 4509/4612 elevated recall regresses. Right aggregate P90 and false-elevated rate regress, and subject 4509 MAE and recall regress. SideOverhead right recall 58.00 → 59.22%; left 59.42 → 59.79%. Simple blend and conservative risk OR introduce false positives; neither is a universal improvement. No full RULA/REBA outcome reference, so this is base lower-arm agreement only, not grand-score agreement. No production promotion.

## Reproduction
```sh
python -m unittest discover -s scripts -p test_measurement_hybrid.py -v
python scripts/measurement-hybrid-audit.py --artifacts artifacts --out docs/measurement-hybrid-audit.json
```
Separate policy JSON files referenced in the main report contain aggregate, subject, task and camera results including missingness, precision and regression failures. No additional model acquisition or EKF tuning undertaken: the preceding smoothing test showed little benefit and a smoother signal does not resolve systematic depth error. Camera guidance should be operationally validated, not a universal 90–135° claim.

## Risk decision calibration (separate experiment)
Leave-one-subject-out calibration explored predicted-angle decision boundaries (low 45–75°, high 85–115°, 2° increments plus canonical 60/100). Reference RULA base lower-arm bins and reported frozen angles remain unchanged. Each fold selects only on three training subjects, requiring no training-subject recall, false-elevation or exact-match regression and a strictly positive pooled recall gain; otherwise falls back to frozen categories. No reference from the fourth subject is used in selection. The upstream frozen backbones remain historically selected on these subjects, so this is not fully independent validation.

Left-elbow decisions remain frozen in every fold. Right elbow calibrated frozen angles: recall 68.39 → 69.05%, false elevated 16.69 → 19.59%, exact 73.06 → 72.58%. With residual angles used strictly as classifier input: recall 68.39 → 68.99%, false elevated 16.69 → 18.94%, exact 73.06 → 72.75%. Reject both. These data do not establish a safe change to decision boundaries. Full fold-specific results: [risk calibration](measurement-risk-calibration.json).

```sh
python scripts/measurement-risk-calibration.py --artifacts artifacts --out docs/measurement-risk-calibration.json
python -m unittest discover -s scripts -p test_measurement_risk_calibration.py -v
```

# Supplied v7 ("ship ready") review and locked component export
All seven bundle tests pass under unittest. They do not prove improved accuracy, production readiness or independent validation. Reproduced three counterexamples:
- Direction-only rescaling leaves the elbow angle invariant: changing lengths from 0.1/5 to 5/0.1 leaves 45° unchanged. On 20,138 finite real pairs, nominal reconstruction differs from raw by at most 6.59e-8 degrees (floating-point error). It does not reconstruct depth or enforce endpoint distance.
- With confidence .01 and SideOverhead label, backbone 80° and alternate 130°, router returns 120° (80% alternate), contradicting low-confidence fallback. Subject-level guard tracks estimator disagreement, not actual reliability and its outcome depends on sequence order.
- Grand-score evaluator passes a CSV containing one correct score and three missing elevated predictions. The independent evaluator also reports independent when no training subject list is submitted. Neither enforces complete expected frame IDs or checks the baseline. The within-one criterion is meaningless for binary lower-arm categories; RULA and REBA grand-score action boundaries must not be conflated.

## Real replay on existing historical cohort
Frozen blend elbow backbone; per-recording, per-side v7 state reset to avoid ordering and cross-camera contamination. 10,072 frame-views, 24 recordings, four historically exposed subjects. Same reference and frame IDs as previous hybrid audit. No parameter changes or fitting.

| Method | Side | MAE ° | Exact base band % | Elevated recall % | False elevated among reference-low % |
|---|---|---:|---:|---:|---:|
| Frozen | L | 11.80 | 74.80 | 70.62 | 14.97 |
| Residual candidate | L | 11.69 | 75.05 | 70.90 | 14.79 |
| V7 direct | L | 18.55 | 72.17 | 93.67 | 80.48 |
| V7 guard | L | 12.19 | 75.14 | 71.36 | 15.62 |
| Frozen | R | 11.20 | 73.06 | 68.39 | 16.69 |
| Residual candidate | R | 11.15 | 73.68 | 69.46 | 17.03 |
| V7 direct | R | 20.37 | 68.08 | 91.59 | 81.58 |
| V7 guard | R | 11.45 | 74.17 | 70.28 | 17.61 |

Reject v7 for production. Its disagreement guard limits damage from blending with raw geometry but does not guarantee non-regression. Existing residual candidate remains shadow, not approved. No full RULA/REBA ground truth, no new license clearance, no production edit.

## Locked CSV
Exported separately: `ergobuild_locked_retrospective_component_scores.csv`, 40,288 rows (four component observations per frame-view; not 40,288 independent observations), exact native frame IDs, recording/camera/subject IDs, scoring-component identity, reference and both frozen/candidate scores and angles, explicit retrospective status in every row. SHA-256: `411abfdcb90ad5f41a0462f7af7eeb072a4e73cf54639bc0cb8c035dcd26c1fb`. Blank predictions remain blank. Base elbow and knee component categories are not grand scores. Original 12 training/selection subjects, four frozen holdout subjects, and two historical arm-test subjects 4801/4827 account for all 18 COMFI participants. None can be called untouched after these comparisons. Full grand-score evaluation needs new independent recordings with reference assessments or independently specified complete scoring inputs; a new cutoff or evaluator cannot create the missing data.

Reproduction (requires supplied v7 bundle and cached artifacts):
```sh
python scripts/measurement-v7-audit.py --artifacts artifacts --bundle /path/to/ergobuild_ship_ready_v7 --csv ergobuild_locked_retrospective_component_scores.csv --out docs/measurement-v7-audit.json
```

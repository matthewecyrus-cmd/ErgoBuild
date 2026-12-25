# Temporal and bone-length evidence (v4 review)
Validation only; no production routing or scoring changes. The uploaded v4 bundle had two passing synthetic tests and a failing end-to-end gate test. Its parent-first length correction was evaluated rather than accepting the bundled pipeline: it is not inverse kinematics, has no reprojection or depth objective, and its smoothing can cross recording gaps. Reimplemented the temporal operations with explicit native ID stride, immutable Hampel windows, missing-value preservation, circular angle handling, and offline quadratic smoothing. The endpoint-only method uses the law of cosines and confident per-recording median lengths (at least 20 anchors), retaining the original estimate if the triangle is infeasible or the original angle is missing. Neither method fits the reference or uses another camera.

## Actual recorded data
Native 40 Hz subject 4827 Heavy, Crouching and SideOverhead cameras 0/2, 6,666 frame-views. Anatomical COMFI reference magnitude, per-frame alignment, hash-verified reference. Separate cross-subject check uses 10 Hz MediaPipe Full direct tracks from subjects 4509, 4612, 4665, 4687 (10,072 frame-views, 24 recordings); do not pool these different estimator/cohort results. Existing frozen 10 Hz pipeline evaluated separately; it is substantially stronger than raw MediaPipe and must remain the comparator for promotion.

| Native right elbow | Raw MAE | Bone correction MAE |
|---|---:|---:|
| Crouching c0 | 16.65 | 16.71 |
| Crouching c2 | 8.49 | 8.63 |
| SideOverhead c0 | 30.32 | 19.80 |
| SideOverhead c2 | 29.77 | 21.15 |
| All | 26.43 | 18.86 |

Native right elbow P90 41.86 → 37.85; base lower-arm exact agreement 49.41% → 55.94%, elevated recall 82.37% → 79.35%, false elevated among reference-low frames 85.89% → 69.14%. SideOverhead P90 remains roughly 39–40 degrees. All-frame endpoint alternative: MAE 21.32°, exact 57.82%, elevated recall 73.20%. Native left endpoint alternative lowers MAE 20.32° → 17.88° but exact 63.86% → 62.39%. Coverage here means finite estimates, not validated observability: even low-confidence raw fallback is counted as numeric coverage. These are lower-arm base bands only, not whole RULA.

Cross-subject raw Full right elbow MAE 25.66° → 25.17° for length projection, elevated recall 92.31% → 91.25%. Left all-endpoint reduces MAE 23.35° → 22.38°, exact 68.13% → 69.41%, but elevated recall 90.02% → 88.34%. Improvement does not establish broad generalization. Temporal smoothing alone barely changes native errors and does not improve the locked candidate consistently: frozen left/right elbow MAE 11.798/11.202 → 11.804/11.199; left/right knee 5.764/7.371 → 5.772/7.322. All four still fail the existing release gate. Head/wrist smoothing offers no material improvement.

## Decision
Keep the new methods as reproducible shadow candidates. No changes to production, no threshold relaxation, no new model dependencies. The observed bone correction improves difficult raw elbow estimates but does not beat the frozen pipeline under a comparable held-out release test; elevated recall regresses. Smoother signals and lower average angle error alone are not evidence of safer ergonomic decisions. A subsequent candidate should be tested against the actual frozen per-joint winner on disjoint recordings, not just a weaker raw detector. No human-review feature is presumed.

Run using cached artifacts:
```sh
python -m unittest discover -s scripts -p test_measurement_temporal_refiner.py -v
python scripts/measurement-temporal-audit.py --artifacts artifacts --reference artifacts/head-hand-reference --out docs/measurement-temporal-audit.json
python scripts/measurement-endpoint-audit.py --artifacts artifacts --out docs/measurement-endpoint-audit.json
```

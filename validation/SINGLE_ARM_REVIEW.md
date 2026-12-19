# Single-camera COMFI arm review • December 19, 2026

**All three pooled metrics passed for participants 4801 and 4827. The eight-person development comparison failed.** Treat this as an exploratory offline result. Parameter selection included looking at the two participants' errors. The two are no longer independent validation for this rule. No browser, production scoring or external REHAB24-6 policy changed.

[Two-person results](single-review-scores.json) · [Eight-person results](single-development-scores.json) · [Estimator](../scripts/single_arm_review.py)

## Pooled two-person comparison

Each of 12 recordings was processed alone. There are 5,454 frame records from two views of 2,727 time points. Simultaneous views are correlated. Both frame sets count for pooled reporting. The estimator never looks up a second camera. The two tracker orientations are restored passes over one image.

| Angle | MAE | P90 | Available | Coverage | Band agreement |
|---|---:|---:|---:|---:|---:|
| Left elbow | 4.276° | 8.105° | 5,454 | 100% | 91.29% |
| Right elbow | 4.627° | 9.872° | 5,454 | 100% | 87.53% |
| Right upper arm | 4.633° | 9.965° | 5,186 | 95.09% | 91.82% |

The original limits are MAE ≤5°, nearest-rank P90 ≤10°, coverage ≥95% and agreement ≥85%. The upper-arm P90 passed by about 0.035°. The score script separately recomputes each gate. Predictions have no reference inputs.

## Where it fails

- Participant 4801 had right-elbow agreement of 84.07%. Participant 4827 had right-elbow P90 of 10.37° and right-upper-arm MAE/P90 of 5.14°/10.64°.
- Upper-arm MAE/P90 was 4.63°/9.94° for camera 0 and 4.63°/9.97° for camera 2. Camera 2 right-elbow P90 was 10.27°.
- Across eight earlier participants the upper arm reached 5.73° MAE, 12.11° P90, 95.17% coverage and 83.16% agreement. Neither elbow passed overall. The development replay uses earlier fold models with fewer training people than the all-person models. It is a separate check, not an equivalent holdout.
- This result does not resolve the failures on REHAB24-6. New, unseen people and other movement types are needed to establish transfer.

## Why the result changed

[Run 50508710418](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50508710418) fused paired cameras. This comparison starts from its individual per-camera component predictions. Elbows retain the two lowest of three direct estimates, averaged. Upper-arm pitch combines sequence and limb direction angles at 20% each and compact pitch at 60%. A slow arm with lowered hips triggers a gradual pitch reduction up to 15% of the three-model mean. This correction can misinterpret camera motion or unusual postures. A full recording is required for scale, smoothing and confidence ranking.

| Upper-arm experiment | MAE | P90 | Available |
|---|---:|---:|---:|
| Original isolated median, 2% exclusion cap | 5.274° | 11.158° | 5,348 |
| Revised estimate, all frames | 4.927° | 10.488° | 5,454 |
| Revised estimate, 2% cap | 4.778° | 10.225° | 5,348 |
| Revised estimate, 5% cap without descent correction | 4.781° | 10.541° | 5,186 |
| Revised estimate, 5% cap with descent correction | 4.633° | 9.965° | 5,186 |

The revised rule withholds up to 5% of upper-arm estimates per recording by smoothed motion speed plus disagreement. Ties are retained. All 268 withheld estimates count against coverage. No elbow estimates are withheld. We explored multiple weights, motion rules, filters, regression models and exclusion policies on these data. The improvement depends on the exclusion policy.

## Reproduction

Use the branch scripts with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. The [replay script](../scripts/replay_single_review.py) lists 14 numbered GitHub artifact ZIPs with source runs and SHA-256 digests. In an empty working directory containing those ZIPs named by artifact ID, run `python /path/to/scripts/replay_single_review.py`. The script verifies each archive, regenerates development predictions, reuses saved component predictions for the two-person review, and writes local predictions and score files. Run `python -m unittest discover -s /path/to/scripts -p test_single_arm_review.py` for regression tests. Artifacts have limited retention.

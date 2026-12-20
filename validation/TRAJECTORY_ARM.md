# Single-camera arm motion experiment · December 20, 2026

**All three pooled measurements pass. Release remains blocked.** Both elbows have errors above target on the additional camera views. Only 7 of 36 recordings pass all three measurements individually, including 3 controls, 3 additional views and 1 additional activity recording.

The training set contains 148 recordings from 16 people, including 28 additional recordings with 13,260 sampled frames. Neither 4801 nor 4827 enters training. We examined their errors while choosing the blend, calibration, temporal filter and uncertainty rules. These two people are development cases. Performance on new people is unknown. Freeze the candidate before collecting independent evidence.

## Results

The four requirements are MAE ≤5°, P90 ≤10°, availability ≥95% and posture-band agreement ≥85%. All comparisons use unrounded values. The pooled row for each measurement combines the three groups and weights frames equally. Views of the same movement are correlated. Each angle has 15,314 estimates for 16,104 reference frames. Omissions count against coverage. Errors and agreement use the available estimates.

| Group | Measure | MAE ° | P90 ° | Coverage | Agreement | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| pooled | leftElbow | 4.791 | 9.955 | 95.09% | 88.10% | Pass |
| pooled | rightElbow | 4.676 | 9.979 | 95.09% | 87.24% | Pass |
| pooled | rightUpper | 4.485 | 9.539 | 95.09% | 92.67% | Pass |
| control | leftElbow | 3.773 | 7.639 | 95.09% | 92.36% | Pass |
| control | rightElbow | 4.306 | 9.326 | 95.09% | 87.79% | Pass |
| control | rightUpper | 4.633 | 9.792 | 95.09% | 92.38% | Pass |
| views | leftElbow | 5.020 | 10.507 | 95.09% | 89.16% | Fail |
| views | rightElbow | 5.217 | 10.978 | 95.09% | 87.20% | Fail |
| views | rightUpper | 4.397 | 9.440 | 95.09% | 92.42% | Pass |
| activities | leftElbow | 5.618 | 11.409 | 95.11% | 82.50% | Fail |
| activities | rightElbow | 4.496 | 9.497 | 95.11% | 86.71% | Pass |
| activities | rightUpper | 4.421 | 9.389 | 95.11% | 93.22% | Pass |

## Right elbow correction

The previous run at commit 7801a25 had a pooled right elbow P90 of 10.313°. Low elbow detector confidence coincided with overestimation during elevated arm motion. The candidate smooths confidence over time and scales a bounded adjustment (−6° to +2°) by predicted arm pitch. We compared several correction strengths and signals on these same recordings, so the result is exploratory. This change applies after the coverage decision. We compared the saved predictions frame by frame and verified identical masks, left elbow estimates and upper arm estimates.

Right elbow errors over 10° fell from 1,675 to 1,524 among 15,314 reported frames. The new pooled P90 of 9.979° has little margin. Participant 4801 has right elbow MAE 4.353° and P90 9.381°. Participant 4827 still exceeds both limits with MAE 5.113° and P90 10.697°. The additional views still miss both elbow targets and the additional activities miss the left elbow target. The count of fully passing recordings remains seven. Repeat on new people before any deployment.

## Method and limitations

The [trajectory model](../scripts/trajectory_arm.py) uses changes in arm, hand and torso geometry relative to the same recording. Its standalone errors exceeded the targets. The [combined candidate](../scripts/trajectory_review.py) uses it alongside the sequence, limb, compact and reach networks. It trims the upper-arm estimates, uses observed movement range and apparent shoulder orientation to adjust elbows, combines them with the prior 120-recording fit, and restores short motion peaks. The asymmetric offsets and gains are empirical development choices. They may fail on other workers, different handedness, mirrored images or unfamiliar motion. The algorithm needs a complete 10 Hz recording.

Uncertainty uses model disagreement and motion speed, plus detector confidence and the previous fit for elbows. Each angle may omit at most 5% of each recording. No inference call uses reference angles, participant, camera or task IDs. The scorer reads reference angles after predictions are saved.

The [audit file](trajectory-audit.json) includes the prediction SHA-256, pooled metrics, comparisons and individual trial scores under each group's **robust** entry. The [independent calculation](../scripts/audit_trajectory.py) checks coverage and all four metrics for each trial and verifies the passing trial lists. Repeating inference and scoring with the same trained weights produced identical audit files.

## Replay

Use a fresh working directory with the 55 numbered GitHub Actions ZIPs listed in [the original replay](../scripts/replay_single_review.py), [frozen inputs](frozen-artifacts.json) excluding research, alternate and reference folders, [expanded inputs](expanded-inputs.json) and [broader inputs](broader-inputs.json). These archives have limited retention. The replay checks their SHA-256 values before extraction. Regenerated archives require new provenance checks.

Run `python /path/to/scripts/replay_trajectory.py` with assertions enabled. The replay runs training in stages to limit peak memory. The measured run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and single-threaded OpenBLAS per worker. scikit-learn and joblib are also required by prior imports. Compare trajectory-audit.json against the committed results. Floating point differences across platforms can affect model weights.

Run `PYTHONPATH=/path/to/scripts python -m unittest test_expanded test_broader test_trajectory` for 15 focused tests.

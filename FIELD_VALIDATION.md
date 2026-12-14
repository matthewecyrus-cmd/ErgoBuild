# Field validation — third remediation pass (QA only)

## Baseline (pre-pass-3 build, 2026-12-14)

Eight 6-second static-image clips; three scheduled samples per second. No employee photographs or video are stored in this repository. Reference angles are approximate manually estimated 2-D angles, not certified ground truth. Coverage reflects accepted samples, not proven accuracy.

| Test | Posture | Accepted / scheduled | RULA | REBA |
|---|---|---:|---:|---:|
| 01 | Standing | 17/18 | 4 | 4 |
| 02 | Seated | 18/18 | 4 | 5 |
| 03 | Slight lean | 18/18 | 3 | 3 |
| 04 | Moderate bend | 18/18 | 6 | 7 |
| 05 | Deep squat | 4/18 | 6 | 8 |
| 06 | Overhead | 3/18 | 6 | 7 |
| 07 | Repeat bend | 5/18 | 6 | 6 |
| 08 | Repeat overhead | 2/18 | 7 | 8 |

Total 85/144 = 59.0%; tests 01–04: 71/72 = 98.6%; tests 05–08: 14/72 = 19.4%.

## Candidate changes

- EK-020, EK-024: explicit seated support confirmation; supported sitting excludes knee-flexion adjustments in the REBA approximation and omits inappropriate knee/hip posture-indicator bars. Elbow indicators are omitted for unloaded, very low repetition tasks, but actual elbow angle remains visible. This is not a finding of no risk.
- EK-021, EK-029, EK-032: experimental symmetric two-point wrist bend estimate, separate vertical neck reference and signed torso-relative neck-axis proxy, and geometric trunk-thigh hip angle instead of copying trunk angle. Wrist plane and twist, actual head orientation, and individual joint visibility still require manual confirmation. Changes to estimated scoring inputs invalidate blanket claims of parity with the old pipeline; worksheet validation remains necessary. The legacy direct calculator tests still cover historical numerical behavior. A hand-specific model and calibration may be needed if real wrist agreement remains poor.
- EK-026: offline uploaded clips use full pose model and independent IMAGE inference at a 3 Hz source-time grid. The decoder must reach each requested frame before inference. No dependence on playback speed; do not impute missing scores. Persist detection, visibility, rejection and error diagnostics. Live mode remains a separate runtime path.
- EK-022, EK-025, EK-027, EK-028: context-neutral recommendations, independent action severity, explicitly provisional summary under poor tracking or below 80% coverage; retain observed peaks, but require verification rather than automatic engineering actions for incomplete data. Report angle bands are screening indicators, not universal safe ranges.
- EK-023: elbow flexion in peak and average reports.
- EK-030/031: require consecutive source-time samples for sustained score; insufficient data is null/N/A in storage, screen, single and comparison reports; old zero or missing scores are not replaced with peak scores.

References for review: Google MediaPipe Pose and Hand Landmarker docs; Cornell RULA/REBA worksheet; UPV Ergoniza RULA/REBA scoring guidance (https://www.ergoniza.upv.es/en/?method=rula and https://www.ergoniza.upv.es/en/?method=reba).

## Re-test and release criteria

Use identical clips in the new standalone HTML, with no load, 1 repetition/min, short duration, good coupling. Confirm seated support for test 02 only, select seated motion profile for that test. Record changed configuration separately; do not interpret score changes as exact apples-to-apples if context has changed. Keep earlier PDFs intact. Start with 05 and 08. Aim for >=90% coverage on all static clips, then rerun 01–04 and remaining clips. Compare the visible side and use the vertical neck reference for the prior 2-D measurement convention; establish a separate torso-relative reference for new neck estimates. Manually measure wrist/hand and elbow landmarks using suitable images; if unavailable, mark unverified. Check diagnostics for every failed sample. Do not weaken quality checks to inflate coverage.

No motion/repetition validation is implied by the photo-derived clips. Full RULA/REBA worksheet component validation, true video and live camera, hand-specific uncertainty, browser/Windows runtime, long-session storage and IT authorization remain required. No production release or main-branch merge.

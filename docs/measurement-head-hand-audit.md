# First native-rate head/hand diagnostic — CPU cached evidence

The supplied `ergobuild_finish_line.zip` passed all four local tests. It fixes the all-empty gate and the lower-elbow boundary example, but still accepts a single surviving matched pair per joint without a fixed ID manifest, uses pairwise survivors, and collapses severe knee categories. Its promotion wrapper still accepts a self-attested license string and counted pairs rather than independent full-assessment evidence. Its generic modifier thresholds are not validated, midpoint shrug cannot measure both sides, unsigned wrist bend is not anatomical flexion/deviation, and its RSI posture multiplier remains inconsistent with the corrected TypeScript implementation. This bundle has no new video inference, full RULA/REBA tables or NIOSH calculation. Existing code remains the basis, not replaced by the bundle.

Previous RNLE addition is already verified in [Actions run 51827078885](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/51827078885); no change to production scores.

## Recovered full-landmark tracks

Previously cached BlazePose Heavy native-rate artifacts 17799950529 (Crouching cam 0), 17798963414 (Crouching cam 2), 17799776022 (SideOverhead cam 0), 17800475457 (SideOverhead cam 2) contain all 33 world and image landmarks including head and hand, plus both confidence channels. Exact model SHA and CPU validation metadata checked, no new inference. Reference [run 51827298874](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/51827298874) pulled only two aligned anatomical CSV members, artifact 17864812570. 689 Crouching and 2,644 SideOverhead native frames, each camera separately, 6,666 frame/view observations. All row counts match 40 Hz frame IDs (aligned CSV row ordinal; no explicit frame column). Both reference file hashes checked. This is one previously examined subject, not independent validation.

## Fixed projected geometry

Head orientation estimates from nose/ear direction relative to shoulder/pelvis body frame. Wrist geometry uses wrist and index/little-finger points to establish longitudinal and transverse hand axes and decompose the forearm direction. Reject degenerate axes rather than produce neutral. No reference-driven sign/offset fitting. Compared **magnitudes** of projected geometric proxies against magnitudes of anatomical model DOFs; these are not established equivalent definitions. True forearm axial rotation and independent clavicle elevation remain unmeasured.

| Measurement | Crouching MAE | SideOverhead MAE | All-frame MAE | Coverage at both archived confidence channels >= .65 |
|---|---:|---:|---:|---:|
| Neck pitch | 19.81° | 14.64° | 15.71° | 100% |
| Neck yaw | 3.99° | 11.97° | 10.32° | 100% |
| Neck roll | 19.17° | 20.76° | 20.43° | 100% |
| Left wrist flexion | 5.86° | 13.60° | 12.00° | 97.8% |
| Right wrist flexion | 12.92° | 31.17° | 27.40° | 39.7% |
| Left wrist deviation | 17.65° | 9.89° | 11.50° | 97.8% |
| Right wrist deviation | 42.75° | 31.01° | 33.44° | 39.7% |

Crouching neck yaw and left wrist flexion are promising limited-task results, not validated measurements across views. At .65, the right wrist retains only 24.8% of SideOverhead observations; even retained right deviation has 33.77° all-task MAE. Neck pitch magnitude correlation is negative, neck yaw overall correlation .20; low risk cannot be inferred from confidence. No score flags promoted. Compare landmark proxy definitions to independent reference marker geometry next, then evaluate genuinely independent subjects and full outcomes. No additional model/license decision, GPU, or user review requirement was introduced.

Reproduce with existing artifact directories and 17864812570 unpacked to artifacts/head-hand-reference:

```sh
python -m unittest discover -s scripts -p test_measurement_head_hand.py -v
python scripts/measurement-head-hand-audit.py --artifacts artifacts --reference artifacts/head-hand-reference --out docs/measurement-head-hand-audit.json
```

Full [per-task and camera metrics](measurement-head-hand-audit.json). Four geometry tests pass locally; all 40 previously existing tests remain separate.

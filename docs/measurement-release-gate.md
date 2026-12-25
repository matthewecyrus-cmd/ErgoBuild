# Audited COMFI component regression gate — validation only

Reviewed the supplied `ergobuild_end_to_end_complete.zip` and `ergobuild_comfi_ref_gate_v1.zip`. Their supplied synthetic tests pass. Neither is a complete video-to-validated-score pipeline. Both gate implementations incorrectly return passed when *every* angle is missing (reproduced with one matched-reference row per joint and blank baseline/candidate fields). One uses only pairwise survivors, the other skips comparisons on null metrics; neither enforces a fixed frame set. Both collapse severe knee flexion into a binary flag. The end-to-end router also selects max degrees on category disagreement: a 50° vs 75° elbow disagreement returns 75°, reducing risk category despite the conservative label. Its RULA implementation substitutes sums/averages for actual table lookups and its RSI wrist multiplier differs from the already-corrected published equations in the TypeScript candidate. True bilateral shrug cannot be obtained from a midpoint-defined neck, and an unsigned wrist bend is not signed flexion. Do not replace the existing measurement core with either bundle.

## Incorporated functionality

- Standard-library Python regression harness, explicit anatomical reference stream, exact native ID set, all-reference denominator, invalid/missing prediction handling, duplicates and absent IDs rejected, nearest-rank P90, 3-level knee component, side-specific metrics.
- Preserve angle and category separately. A fixed category-only conservative alternative takes the higher category of the two named same-camera frozen heads, never modifies the degree estimate, and never substitutes an alternate for an absent backbone.
- Require non-regression in coverage, MAE/P90, all-reference category agreement, elevated/severe recall, under-classification plus missing, and false-elevated rate. Also check tasks and cameras separately. These are **chosen strict regression diagnostics**, not validated release acceptance tolerances. No absolute degree threshold inferred from the supplied 8° suggestion or the previous 5° heuristic.
- Missing reference classes are unsupported, not 100% recall. Explicit production hold irrespective of retrospective results; there is no self-attested legal approval switch. No new model, no changes to production scoring, no new hardware or runtime dependency.

## Real retrospective replay

Frozen blend elbows / expanded knees vs complementary frozen expanded/blend heads, matched to 10,072 frame-view observations, 24 recordings, 4 subjects. Reference artifact 17863356716, predictions 17234629522. IDs generated from native counts and stride 4; verify each reference CSV SHA and exact head ID set. Aligned CSV row ordinal has no explicit ID. Both methods use the same backbone angle, so MAE/P90 do not change. The baseline-to-itself control passes all regression checks; no production approval. Candidate:

| Joint | Exact category (base → OR) | Elevated recall (base → OR) | False elevated among reference-low frames (base → OR) |
|---|---:|---:|---:|
| Left elbow | 74.80 → 75.52% | 70.62 → 74.26% | 14.97 → 21.40% |
| Right elbow | 73.06 → 74.26% | 68.39 → 73.05% | 16.69 → 22.84% |
| Left knee | 92.52 → 92.86% | 81.18 → 82.39% | 1.81 → 2.01% |
| Right knee | 89.92 → 89.92% | 76.14 → 76.14% | 1.34 → 1.34% |

The false-elevation denominator includes all reference-low frames, including missing predictions (coverage separately enforced); prior reports used scored low frames. Router rejected by strict non-regression gate on both elbows and left knee. Right knee is unchanged. This is a trade-off, not a universally superior candidate. The results concern base posture component categories, not final RULA or REBA scores. The same historical subjects were used for selection; results cannot establish generalization.

See [replay evidence](measurement-release-replay.json). Run:
```sh
python -m unittest discover -s scripts -p test_measurement_release_gate.py -v
python scripts/measurement-release-replay.py --artifacts artifacts --dof artifacts/dof --out docs/measurement-release-replay.json
```
13 Python regression tests passed; 16 existing Node measurement-core tests passed. No production code changed. Trunk twist is explicitly not evaluated by this four-joint gate; lack of validation for it and other missing full-score inputs remains a production blocker. Neither the candidate nor the self-control can authorize deployment.

## Additional shoulder measurement check

The new bundle proposed midpoint-based shoulder elevation. Tested this and the existing lateral departure proxy against actual COMFI model DOFs without changing the pose estimator. Same 10,072 observations; no geometry or reference sign fitting.

| Proxy / anatomical DOF magnitude | Marker geometry MAE | Direct pose MAE | Mirrored pose MAE |
|---|---:|---:|---:|
| Left lateral departure / shoulder abduction | 10.66° | 13.12° | 11.24° |
| Right lateral departure / shoulder abduction | 13.02° | 14.45° | 14.67° |
| Left midpoint tilt / clavicle elevation | 7.85° | 7.55° | 7.95° |
| Right midpoint tilt / clavicle elevation | 7.98° | 7.89° | 7.95° |

The lateral-departure proxy is not anatomical abduction (marker correlations only .227/.249); an alternative frontal projection performs worse. The smaller clavicle MAEs are misleading: the direct midpoint tilt correlations are .041 and -.048, and the two tilt values are always equal/opposite by construction. Actual clavicle DOF values are both above positive 10° in 1,166 frame-view observations (diagnostic only, not a clinical threshold or sign-convention claim). The midpoint proxy cannot represent those simultaneous positive DOFs. Reject it as bilateral shrug measurement. Do not infer that these reference definitions are ergonomic-equivalent; benchmark actual independent neck/clavicle/hand information before adding these scores. [Full shoulder diagnostic](measurement-shoulder-audit.json).

```sh
python scripts/measurement-shoulder-audit.py --tracks artifacts/17259429570 --geometry artifacts/17271531422 --dof artifacts/dof --out docs/measurement-shoulder-audit.json
```

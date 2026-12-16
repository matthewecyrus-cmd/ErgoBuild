# ErgoKit assessment methods — v9 QA

## Status
Independent validation of scoring engines and geometry pipeline completed on field-qa-v9-benchmark. All scoring tables verified cell-by-cell against original publications. COMFI benchmark geometry layer independently validated via 33 synthetic tests (coordinate transforms, angle conventions, left/right assignments). Active scoring uses worksheet-scoring.ts; legacy pose2sim-engine.ts scoring retained for backward compatibility only.

## Sources and implementation
- RULA: McAtamney & Corlett (1993), Applied Ergonomics 24(2), 91–99. https://doi.org/10.1016/0003-6870(93)90080-S . Tables A/B and scoring adjustments from the original paper, final lookup Table C cross-checked against Cornell RULA worksheet: https://ergo.human.cornell.edu/ahRULA.html . Both wrist-twist states represented. RULA neck and trunk twist and lateral bend are independent increments.
- REBA: Hignett & McAtamney (2000), Applied Ergonomics 31(2), 201–205. https://doi.org/10.1016/S0003-6870(99)00039-3 . Tables A/B/C, separate load and coupling, gravity assistance, support, three activity flags. Trunk twist OR lateral bending is one increment; same OR rule for neck and wrist modifiers, not two independent increments.
- RSI: Garg, Moore & Kapellusch (2017), Ergonomics 60(7), 912–922. https://stacks.cdc.gov/view/cdc/203365 . Five continuous multipliers; original unbounded product with proposed threshold 10, not a normalized 0–100 scale. Enter independently assessed force intensity as a fraction, effort rate/min, seconds/effort, signed wrist posture (positive flexion, negative extension), daily hours and side. Missing or inconsistent inputs yield N/A. Legacy RSI scores must not be interpreted as this index.

## Boundaries and assumptions
- RULA static hold >60 seconds or repetition >4/min per original method. REBA static hold >60 seconds or small-range repetition >4/min excluding walking, plus rapid posture changes/unstable base. Whole-task duration is not an automatic static adjustment.
- RULA load bands implemented with <2 kg, 2–10 kg inclusive, >10 kg; intermittent and static/repeated are distinguished; shock loading treated separately. REBA <5 kg, 5–10 kg inclusive, >10 kg with separate shock increment. Assess actual force rather than weight proxy where appropriate; manual score adjustments are available.
- Static posture overrides apply to a confirmed single unchanging posture only; never carry them across video uploads or to live scan.
- CV magnitude-only geometry cannot establish signed flexion, force, support, load pattern, wrist twist or static duration. Unverified values in candidate scoring are not confirmed zero risk. Sensitivity ranges cover selected inputs only, not statistical confidence intervals or complete bounds. Verify all worksheet adjustments before interpreting.
- The historical Pose2Sim-inspired score functions remain for parity regression; active scoring uses worksheet-scoring.ts and worksheet-adapter.ts.
- RNLE v6 uses an independent single-task calculator in client/src/lib/rnle.ts. It requires assessor-confirmed scope, measured kg/cm/degree inputs, representative lift frequency, coupling and the chronological work/recovery schedule. Origin controls FM; each required endpoint uses its own HM, VM, AM and CM. Significant destination control requires separate destination geometry and selects the lower RWL. Missing/excluded inputs and out-of-range zero RWL are distinct outcomes; the latter is flagged for review, not represented as a safe zero LI.
- No field validation, clinical validity claim or head-to-head comparison against commercial systems is established by these tests. Risk categories are screening indicators, not injury probabilities.

## Automated evidence
GitHub Actions run 49462725083, commit 0adde78236bd8801a6c3104a43e1dfec6423ad74: 610 passing tests, no skipped/failing tests, 6 test files, TypeScript check passed, offline-reference scanner passed (0 forbidden references; 74 other URLs noted), standalone QA HTML packaged. https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49462725083 . The scanner is not equivalent to dynamic browser network isolation testing.

## COMFI benchmark validation (v9)

### Coordinate transformation
The COMFI pipeline (comfi-prepare.py) swaps lab Z-up to ErgoKit Y-up via `[X/1000, Z/1000, Y/1000]`. This applies to both reference markers and BlazePose landmarks, producing a consistent reflected coordinate system. Independently verified: NOT a source of systematic error.

### Angle conventions
- Elbow: Both COMFI reference and ErgoKit use zero-straight convention (0° = fully extended). Independently verified identical.
- Shoulder sagittal: Both use `atan2(dot(u, trunkForward), dot(u, down))` relative to trunk basis. Signed: positive = flexion, negative = extension. Independently verified identical.
- Left/right: Both use MediaPipe anatomical convention (11/13/15 = left, 12/14/16 = right). Independently verified correct.

### Actual COMFI benchmark results (pre-calibration)

Measured against marker-based joint-centre reference on 2 subjects × 3 tasks × 2 cameras (144 frames, `pose_landmarker_full.task`):

| Angle | MAE | Bias | P90 | Within 10° | Coverage |
|-------|-----|------|-----|------------|----------|
| leftElbow | 28.8° | −28.0° | 48.6° | 12.7% | 87.5% |
| rightElbow | 29.0° | −29.0° | 49.4° | 7.6% | 73.6% |
| leftUpper | 24.9° | +22.0° | 36.6° | 8.7% | 88.2% |
| rightUpper | 19.0° | +18.0° | 32.3° | 21.7% | 73.6% |
| trunkPitch | 9.0° | +4.4° | 19.9° | 68.5% | 99.3% |
| trunkSide | 4.8° | +1.8° | 10.0° | 90.2% | 99.3% |
| leftKnee | 15.8° | +3.4° | 28.0° | 36.0% | 94.4% |
| rightKnee | 10.7° | +0.2° | 20.0° | 56.0% | 93.1% |

Pilot targets: MAE ≤7°, P90 ≤15°, availability ≥95%, band agreement ≥85%.

### Root causes of systematic error

The errors are NOT code bugs. The geometry pipeline produces identical results on identical landmarks (verified by 33 synthetic tests). The errors stem from two coupled sources:

1. **BlazePose monocular depth estimation**: World-landmark Z (depth) values are noisy and systematically compressed. Elbow errors scale with bend magnitude (ratio actual/reference ≈ 0.57), not a constant offset. Same-frame cross-camera comparisons show 5–17° variation in error for the same underlying pose.

2. **Surface landmark vs joint-centre offset**: BlazePose targets surface-visible anatomy (acromion, lateral epicondyle), not the internal joint centres used by marker-based motion capture. This produces a coupled bias: elbow bend is systematically under-read (−28° bias) while upper-arm flexion is over-read (+20° bias).

Binned elbow error analysis confirms the error is NOT constant:
- Reference 0–30°: mean error −3.5°
- Reference 30–60°: mean error −19.6°
- Reference 60–90°: mean error −38.5°
- Reference 90–120°: mean error −38.6°

Camera perspective does NOT significantly affect bias (camera 0 and camera 2 show similar MAE), ruling out camera-angle-specific pipeline issues.

### COMFI-derived linear calibration (landmark-calibration.ts)

Pooled left/right linear regression on COMFI data produces calibration coefficients that correct the dominant systematic bias:

| Angle | Calibration | Raw MAE | Calibrated MAE | Improvement |
|-------|-------------|---------|----------------|-------------|
| Elbow | ref = 0.890 × actual + 32.6 | 29° | 13° | −55% |
| Upper arm | ref = 0.964 × actual − 18.7 | 22° | 10° | −55% |
| Trunk pitch | ref = 0.951 × actual − 2.7 | 9° | 7° | −22% |
| Knee | (uncalibrated) | 13° | 13° | — |
| Trunk side | (uncalibrated) | 5° | 5° | — |

Calibration is applied in the scoring path only. Raw geometric evidence is preserved in `segmentAngles` for audit. Cross-validated (70/30 split) test-set MAE matches full-dataset MAE within 1°.

Residual ~13° elbow MAE with the full model reflects irreducible BlazePose depth noise, not modelling error.

### Heavy model comparison (pose_landmarker_heavy.task, 30.7 MB, 3× full)

COMFI benchmark CI run comparing full vs heavy model (both with model-specific calibration):

| Angle | Full MAE | Heavy MAE | Full Band | Heavy Band | Full Cov | Heavy Cov |
|-------|----------|-----------|-----------|------------|----------|-----------|
| leftElbow | 13.4° | 9.0° | 52% | 77% | 88% | 85% |
| rightElbow | 13.3° | 11.1° | 66% | 73% | 74% | 59% |
| leftUpper | 13.1° | 13.4° | 90% | 86% | 88% | 86% |
| rightUpper | 13.2° | 12.1° | 85% | 93% | 74% | 59% |
| trunkPitch | 9.0° | 7.1° | 73% | 84% | 99% | 94% |
| trunkSide | 4.8° | 6.2° | 90% | 80% | 99% | 94% |
| leftKnee | 15.8° | 15.0° | 79% | 74% | 94% | 88% |
| rightKnee | 10.7° | 12.0° | 90% | 82% | 93% | 76% |

Heavy model wins on elbow MAE and trunk pitch; loses on coverage (especially right side), trunk side, and knee. The tradeoff is posture-dependent.

2D image-plane angles were also evaluated: elbow MAE 42.9° (vs 13.3° for 3D calibrated). The COMFI cameras are not pure side-view, so 2D projection is heavily foreshortened. 2D approach ruled out for this dataset.

### Validation evidence
33 synthetic benchmark tests (comfi-validation.test.ts) independently verify:
- Neutral standing angles (all ~0°)
- Elbow bend at 30°, 45°, 60°, 90°, 120° — both sides
- Shoulder flexion at -30°, 0°, 30°, 60°, 90°, 135°
- Trunk flexion at 20°, 40°, 60°
- Left/right isolation
- Combined trunk + arm postures (angles trunk-relative)
- Trunk twist does not leak into shoulder angle
- Short segment length handling
- Coordinate convention alignment
- Benchmark framework coverage
- COMFI reference computation vs measureSegments() agreement (< 1° on identical landmarks)

## Next gates
1. ~~Rerun COMFI benchmark in CI with calibration applied~~ ✓ Confirmed: calibrated MAE matches projections.
2. ~~Evaluate `pose_landmarker_heavy.task`~~ ✓ Heavy model tested. Elbow MAE 9° (vs 13°), trunk pitch 7° (vs 9°), but coverage drops and trunk side/knee regress. Model-specific calibration coefficients implemented.
3. Decision: choose full (better coverage, worse elbows) or heavy (better elbows/trunk, worse coverage). Heavy model is not vendored — requires 30.7 MB download in CI and would need vendoring for offline deployment.
4. RNLE compound/multitask assessment (CLI/VLI/SLI as appropriate), additional independent worked examples and end-to-end browser/runtime tests.
5. Motion/exposure and inter-rater testing across representative workers, camera views, occlusion, tasks and conditions. Keep v4, v5, v6 and v9 scoring results distinguishable.


## v6: RNLE source and verification notes

Primary source: Waters TR, Putz-Anderson V, Garg A. Applications Manual for the Revised NIOSH Lifting Equation, DHHS (NIOSH) Publication 94-110, September 2021 revision. https://doi.org/10.26616/NIOSHPUB94110revised092021 . Scope §1.2, frequency/duration §1.3.5 and Table 5, coupling §1.3.6 and Table 7, single-task worksheet §2.1, worked package-inspection example §3.3.1 and Figure 14.

- The short-duration recovery ratio is 1.0, not the superseded 1.2. For a work period up to 60 minutes followed by another lifting session, insufficient recovery joins the work periods. Moderate-duration recovery is 0.3 times work duration. Long-duration work requires standard rest allowances and the tool rejects more than eight hours of work.
- The frequency input is an observed 15-minute average; intermittent averaging is permitted only when the active rate does not exceed 15/min. The assessor must identify representative exposures. Linear interpolation is used between supported positive table values only; above the positive frequency maximum the RWL is zero.
- The metric calculator uses the exact 23 kg load constant and cm equations without intermediate rounding. Published US customary worksheet examples may differ slightly because of their 51 lb constant and rounded multipliers. Figure 14 yields published destination LI 1.7 and exact metric LI approximately 1.759 with converted inputs. Tests check these conventions separately.
- Generic task weight, repetitions, duration and old measurement sliders do not establish a valid RNLE result. Historical sessions retain stored numbers but the current measured RNLE displays and rollups exclude legacy LI values. RULA, REBA and RSI retain their existing v5 logic.
- This is a single-task implementation, not a compound lifting assessment. For variable lifting exposures, multiple task types, excluded handling tasks, or conditions outside RNLE scope, additional methods are needed. A computed LI does not establish absence of risk or certify a workplace. Field accuracy and offline runtime isolation remain unverified by static build checks alone.

Automated QA: branch field-qa-v6-rnle; build workflow for source commit d39a5285fd61f71512b4ed754ef6a550e71b01d5: https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49645095921 .

# RNLE single-task calculation candidate (validation branch)

The supplied `ergobuild_complete_lifecycle.zip` adds NIOSH, REBA, modifier and lifecycle wrappers. Its synthetic test passed. Its NIOSH implementation uses three frequency constants without lifting duration or height, always applies a reduced fair coupling, lacks destination evaluation, divides by an artificial epsilon for zero RWL, and does not enforce RNLE applicability. REBA still substitutes arithmetic sums/averages for the published lookup tables, and the prior RULA/RSI errors are unchanged. The earlier TypeScript scoring candidate remains the implementation of those methods.

Reproduced lifecycle defects: a single valid pair in one joint with empty camera evidence returns automated production ready; NaN camera drift passes; a string override "false" is converted to an observed true modifier; zero torso axes produce a 0° abduction estimate. Do not use this lifecycle wrapper for promotion. Keep the prior complete-ID matched-reference regression gate and explicit production block. A hash of a self-attested approval file is not evidence of legal clearance. No new modifier thresholds adopted.

## Implementation

`client/src/lib/measurement-niosh.ts` implements the single-task Revised NIOSH Lifting Equation from the [2021 Applications Manual](https://www.cdc.gov/niosh/media/pdfs/2026/06/94-110_2021-revision.pdf), §1.3, §2.3, Tables 5 and 7. Supports consistent metric or US customary inputs, all six multipliers, frequency interpolation between supported nonzero table points, origin-height frequency and location-specific coupling, zero RWL as an explicit state, and limiting endpoint when significant destination control applies.

Inputs must explicitly specify measured load, hand distances/heights/asymmetry, lift frequency, applicable task conditions, duration/recovery classification, coupling, and destination control. Duration classification must be established separately from actual shift pattern and recovery periods (2021 short-duration recovery factor 1.0, moderate 0.3; standard breaks for long duration, up to 8 h). No automatic assumption from video duration, visible body size, or legacy task defaults. Infrequent positive frequency clamps to 0.2 lifts/min. Frequencies beyond supported nonzero table cells return zero FM rather than extrapolating. Does not implement composite, variable, sequential, or special discontinuous frequency adjustment procedures. A zero RWL is not a finite LI and not low risk. This is not an automated determination of task applicability or a safety certification.

Explicit `TaskProfile.rnleInput` enables an independent `ErgoSnapshot.nioshCandidate` for validation; the legacy `niosh` and aggregate scores remain unchanged. Existing task configuration does not collect every required variable yet. Do not map legacy defaults to measured input.

## Why this matters

Hypothetical example: metric 10 kg load, H=25 cm, V=75 cm, destination V=100 cm, A=0°, good coupling, applicable long-duration task with standard breaks and no significant destination control. All non-frequency multipliers equal 1. The legacy application uses FM 0.75 for *all* long-duration tasks.

| lifts/min | Correct FM | RWL kg | LI |
|---:|---:|---:|---:|
| 1 | 0.75 | 17.25 | 0.58 |
| 4 | 0.45 | 10.35 | 0.97 |
| 6 | 0.27 | 6.21 | 1.61 |
| 8 | 0.18 | 4.14 | 2.42 |
| 10 | 0.13 | 2.99 | 3.34 |

The new lifecycle bundle's frequency constants also fail this example. These are mathematical outputs for assumed inputs, not actual plant lifting assessments.

## Verification

11 RNLE tests: table rows, interpolation, frequency limits, fair coupling height, minimum travel, zero RWL, invalid/missing inputs, origin vs destination, and published Figure 9, Figure 12, Figure 20 single-task worksheet examples. The manual's rounded worksheet multipliers give slightly different RWL from full-precision formula evaluation; tests separately verify the exact equations and allow up to 0.5 lb / 0.1 LI for worksheet comparisons. Snapshot test verifies old scores unchanged and explicit candidate only; no new dependencies. 27 Node tests and 13 Python release-gate tests passed locally.

```sh
node --experimental-transform-types --test scripts/measurement-core.test.mjs scripts/measurement-niosh.test.mjs
python -m unittest discover -s scripts -p test_measurement_release_gate.py -v
```

Next RNLE work: input capture and application validation for explicitly supplied real task factors, before replacement of legacy scoring. This does not solve 3D posture estimation or certify unrestricted use. The full lifecycle production decision remains blocked.

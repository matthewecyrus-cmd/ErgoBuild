# Measurement accuracy handoff — December 15, 2026
Base: Claude's field-qa-v9-benchmark branch. Original release/ergokit-rc1 remains unchanged. Do not deploy fitted v9 coefficients based on the development subset.

## Observed results
Independent reanalysis of original COMFI full-model results (Actions 49662551079, artifact 16936124004). Pool both sides; evaluate only matched measured pairs, with baseline coverage separately reported in original report. Refit simple least-squares affine correction on remaining participants/tasks in each fold. Original 2 participants, 3 tasks, 2 cameras, 144 frames; repeated views and frames are correlated. MAE in degrees:

| Test split | Angle | Raw | Affine | Zero-anchored |
|---|---|---:|---:|---:|
| Leave participant out | Elbow | 28.86 | 13.67 | 16.36 |
| Leave participant out | Shoulder sagittal | 22.19 | 10.94 | 17.93 |
| Leave task out | Elbow | 28.86 | 15.31 | 16.50 |
| Leave task out | Shoulder sagittal | 22.19 | 11.27 | 20.27 |

Leave-task-out elbow MAE: crouching 14.33, lifting 12.29, SideOverhead 20.13. The frozen v9 coefficients were developed using all these participants/tasks, so their error on this dataset is IN-SAMPLE and not a holdout result. The full-model frozen elbow transform produces 32.6 degrees at a raw 0 degrees. The signed shoulder transform collapses small extension and flexion toward zero. Reinstated raw scoring in this validation branch and retained all coefficients for experimental comparison. No commercial accuracy claim.

## Disjoint participant experiment
COMFI contains six video archives. The first archive contains only the two eligible development participants; a deterministic search across all six archives selects the first two eligible different participants. Same lifting, crouching, side-overhead tasks and camera 0/2 sampling, twelve frames per trial. Every candidate uses same reference opportunities; missing estimates reduce coverage. No target-driven candidate tuning. Compare raw full/heavy, frozen fitted coefficients, aspect-correct normalized image-depth and hybrid world-depth coordinates, planar bend, preferred-model fallback and weighted/agreement ensembles. The image and hybrid reconstructions are approximations, not camera calibration. Agreement thresholds and confidence weights are provisional. Candidate selection on the new subjects requires a further untouched final validation group.

Validation run: https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49692096249 (first attempt failed due to limited archive selection, corrected in this run). Regression: https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49692572604 (862 tests and TypeScript pass).

## Release decision
Do not replace RC1 until an actual accuracy gain, coverage and posture-band agreement are demonstrated on independently held-out participants. Current target remains 5 degrees MAE, 10 degrees P90, >=95% availability. No head/wrist or human-rated final score validation in this experiment. RTMW3D (ONNX browser-compatible architecture) is a possible next model family if both BlazePose variants remain inadequate. No production integration of a different model is claimed here.

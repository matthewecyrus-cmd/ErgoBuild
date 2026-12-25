# ErgoBuild measurement core — validation only

This branch implements and tests the useful parts of the supplied measurement-engine v2 bundle in the actual TypeScript app, without changing existing risk scores or installing new weights. It is not a production release.

## Evidence

Replay: 10,072 frame/view observations, 24 recordings, four COMFI subjects (4509, 4612, 4665, 4687), Crouching/Lifting/SideOverhead, cameras 0/2 individually. Same direct MediaPipe Full historical world-landmarks in both paths. Three unscored observations (10,069/10,072 scored). ID-keyed native frames, stride 4; archived reference angle parity maximum error below 1e-6 deg. The geometric twist reference is calculated from independent marker joint centers by the defined pelvis/shoulder projection, not a separately measured clinical twist angle.

| Measure | Legacy MAE | Candidate MAE | Legacy P90 | Candidate P90 |
|---|---:|---:|---:|---:|
| Trunk rotation magnitude | 36.90 | 4.80 | 77.24 | 10.65 |
| Trunk inclination (camera vertical diagnostic) | 7.52 | 7.35 | 17.24 | 17.06 |
| Left elbow | 31.30 | 31.30 | 53.81 | 53.81 |
| Right elbow | 33.57 | 33.57 | 56.61 | 56.61 |
| Left/right knees | 12.75 / 11.32 | unchanged | 23.49 / 23.60 | unchanged |
| Left/right upper arm elevation | 11.97 / 11.44 | unchanged | 26.38 / 23.76 | unchanged |

Camera 0 rotation MAE 37.59 -> 4.75; camera 2 36.22 -> 4.84. SideOverhead 44.42 -> 5.84. This is a substantial geometry correction, not a new 3D estimator.

**Elevated twist remains unsolved.** Using the existing app's 20-degree cutoff purely as a diagnostic proxy, total agreement rises 43.94% to 93.71%, and false-elevated rate falls 58.53% to 2.47%; however reference-elevated recall falls from 99.77% (legacy flags most neutral frames too) to 7.28%. There are 426 reference-elevated frame/views, 395 missed by the candidate. Do not promote it as autonomous risk scoring or change the threshold on these evaluation subjects. The central estimate is much improved, but pose-depth attenuation has not been solved. This cutoff is not presented as a published RULA/REBA twist boundary.

Full detail: [measurement-core-replay.json](measurement-core-replay.json).

## Corrected and tested

- World-coordinate anatomical frame with per-side distal flexion, signed sagittal upper arm angle, unsigned elevation, shoulder-line tilt proxy and pelvis-relative trunk rotation. Requires explicit gravity for signed pitch/side/inclination. In app shadow path, uncalibrated gravity-dependent fields remain null.
- Independent RULA table lookup for each side, explicit wrist twist category, no invented components, no complete worst-side claim if a side is missing. The table variant is explicitly the Practical Ergonomics worksheet; do not mix variants. Force shock score 3 independent of mass. Partial component inputs are not a complete reference assessment.
- Independent REBA A/B/C lookups, coupling/force/activity inputs, side-specific scores, and missing-input handling; worksheet golden cells and worked example tested. No production score replacement.
- RSI equations from Garg, Moore & Kapellusch (2017), including corrected flexion exponential and extension >30 degrees; rejects missing/invalid exposure inputs. The supplied v2 used a wrong wrist multiplier. Published cutoff is not a safety certification.
- Existing ErgoSnapshot carries unscored measurementCandidate only for world landmarks; legacy scores unchanged. No production switch.
- Cannot justify true bilateral shoulder shrug using a shoulder midpoint, nor signed wrist flexion/rotation using one hand point, nor neck flexion from an ear midpoint alone. Missing measurements remain null.

## Reproduce

Node 24, no runtime dependencies for tests:
```sh
node --experimental-transform-types --test scripts/measurement-core.test.mjs
```
16 local regression tests passed, including actual snapshot integration. CI uses the same command.

For COMFI replay, extract Actions artifacts 17259429570 (direct/mirror world tracks), 17271531422 (marker joint centers), and 17233121497, 17233517117, 17235696055, 17232347221 (archived reference labels) into directories named by ID. Install numpy on the validation machine. Then:
```sh
python scripts/measurement-replay.py --tracks artifacts/17259429570 --geometry artifacts/17271531422 --reference-parent artifacts --out docs/measurement-core-replay.json
```
No new video/model inference. COMFI v4 CC BY 4.0 (https://zenodo.org/records/17223909); checkpoint commercial permissions remain a separate gate. The replay is retrospective, without a new independent cohort.

## Next measurement integration gate

Do not replace the stronger archived per-joint estimates with direct MediaPipe angles. Incorporate the frozen candidate outputs on overlapping frame IDs and validate measured twist sensitivity on new subjects; acquire actual hand/head/reference measurements for previously unsupported fields. Keep RULA/REBA/NIOSH/RSI scoring and task-factor completeness separate from pose accuracy. REBA lookup and modifier helpers are implemented; full REBA component estimation, NIOSH corrections and production deployment are not complete.

## Reference inventory

The aligned COMFI joint_angles.csv contains 42 columns, including separate cervical, thoracic, clavicle, shoulder, forearm and wrist model degrees of freedom (radians). The [inventory](measurement-reference-inventory.json) is real archive metadata, obtained through range-only reads in [Actions run 51823607343](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/51823607343). These model DOFs are distinct from joint-center geometry; do not silently treat them as equivalent RULA/REBA inputs.

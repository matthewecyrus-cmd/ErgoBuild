# ErgoBuild — ergonomic outcome audit (2026-12-24)

## Purpose

Evaluate the archived single-camera posture estimates by the ergonomic component categories used by the application, rather than by an arbitrary universal degree-error gate. This is a retrospective descriptive audit of frozen predictions, not a production release or a new untouched test after model selection.

## Evidence and reproduction

- [Locked full-body experiment, run 50306145961](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50306145961): prediction artifact 17234629522, `locked-predictions.json`.
- Matching references: artifacts 17233121497, 17233517117, 17235696055, 17232347221 (`temporal-reference.json`).
- [Independent arm experiment, run 51411482503](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/51411482503): artifact 17704960786, five base prediction streams; reference artifact 17272089170.
- Extract the artifacts in folders named by their artifact IDs, except the arm-only reference files under `independent-reference/`. Run `ERGO_AUDIT_INPUT_DIR=/path/to/extracted/artifacts python scripts/posture-outcome-audit.py` with NumPy available. It writes a detailed JSON containing confusion tables, coverage, elevated-component detection, false elevation, and breakdowns by subject/task/camera/recording.
- No training, new inference, video extraction, cross-camera fusion, or production changes were necessary.

## Frozen full-body blend: 24 recordings / four subjects

Subjects 4509, 4612, 4665, 4687. 10,072 sampled frame-view observations (5,036 underlying timepoints, two independently evaluated viewpoints, at 10 Hz). Repeated frames and viewpoints are not independent participants. Reference and prediction IDs match exactly.

| Component | Base coverage | Base exact category agreement | Blend coverage | Blend exact category agreement | Blend elevated detection (including missing) | Blend false elevation among scored lower postures | Blend weighted kappa |
|---|---:|---:|---:|---:|---:|---:|---:|
| Maximum upper-arm elevation | 72.3% | 61.0% | 98.7% | 83.4% | 94.5% (3578/3786) | 3.8% | .834 |
| Mean bilateral elbow flexion | 70.3% | 53.9% | 99.0% | 79.7% | 79.0% (4240/5370) | 20.0% | .593 |
| Trunk inclination | 98.9% | 60.2% | 100% | 81.4% | 98.3% (3249/3306) | 5.3% | .794 |
| Maximum knee-flexion modifier | 88.8% | 71.8% | 100% | 86.9% | 72.1% (2417/3350) | 1.9% | .797 |

Base = archived full_base; blend = archived blend, not necessarily the deployed engine. Exact agreement uses available matched measurements; elevated detection uses all eligible reference observations, counting missing estimates as not detected. Elevated component thresholds used here: upper arm >45°, elbow outside 60–100°, trunk >20°, knee >30°. These are local component flags, not whole-assessment risk levels. Trunk uses total inclination inferred from pitch and lateral angle; upper arm and knees use the maximum side, lower arm uses the bilateral mean as in the app's base scoring convention. Modifiers are not included. The side-specific metrics in the output are important, since bilateral averaging can hide one-sided risk.

The largest remaining misses are the elbow and knee, especially SideOverhead (64.7% and 43.3% elevated detection respectively). The reference peak component category matched in 24/24 upper-arm, 24/24 lower-arm, 19/24 trunk and 17/24 knee recordings. Every reference recording reached the same elevated lower-arm band at least once, so its peak agreement is not compelling on its own.

## Separate historical arm-only cohort

Subjects 4801 and 4827: 5,454 frame-view observations in 12 recordings. The historical final fused arm result uses both cameras and is NOT single-camera evidence. This audit explicitly excludes it. Instead the archived `seqarm-all.json` same-view prediction heads (averaged within each camera separately) yield:

| Component | Coverage | Exact band agreement | Elevated detection |
|---|---:|---:|---:|
| Bilateral mean elbow | 100% | 90.1% | 90.6% (3371/3720) |
| Left elbow | 100% | 90.4% | 91.0% |
| Right elbow | 100% | 86.5% | 84.5% |

For SideOverhead, bilateral agreement is 89.9% and elevated detection 88.4%; right elbow alone 84.8% agreement and 76.7% elevated detection. These figures are not a combined full-body pipeline result. They show that archived single-camera arm predictions contain potentially useful signal; licensing, CPU deployment, and integration would still require verification. No new training or model selection is validated by this descriptive comparison.

## Decision and remaining validation

The data demonstrate a meaningful improvement over raw baseline estimates but cannot establish hands-off final RULA/REBA accuracy, commercial equivalence, or readiness for unrestricted use. COMFI references here lack neck/wrist and other required scoring inputs (e.g., supports, loads, coupling, duration). No expert whole-assessment labels are in these artifacts. Do not redefine missing measurements as low risk, or let strong average agreement hide missed elevated components.

Next: freeze solver/model hunting. Inventory commercially usable CPU-deployable components already in ErgoBuild. Validate the actual end-to-end assessment on independent frame-aligned reference assessments, with the same known task factors, including exact score and action-level agreement, under-classification of higher-risk cases, coverage, and task/view and side breakdowns. This is quality assurance during development, not a proposed human review requirement in the deployed workflow. Determine acceptance criteria from intended use and measured consequences, not a retrofitted universal angle MAE gate. After any component choice using these data, evaluate on fresh independent recordings before claiming generalization.

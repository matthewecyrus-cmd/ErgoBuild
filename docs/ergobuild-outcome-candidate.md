# ErgoBuild outcome candidate — 2026-12-25

## Decision

Keep the existing app and archived single-camera measurement research. Stop production deployment of unverified solver wrappers. Freeze the component routing candidate below for subsequent development validation; this is not an approval for autonomous workplace assessments.

## Reproducible replay

Run `ERGO_AUDIT_INPUT_DIR=/path/to/extracted/artifacts python scripts/ergobuild-outcome-candidate.py` using the five cached artifacts identified in [ergonomic-outcome-audit.md](ergonomic-outcome-audit.md). The replay emits `ergobuild-outcome-candidate.json`, with per-component and task metrics. It chooses the archived expanded prediction for both knees and blend predictions for the remaining supported angles, keyed strictly by the same subject/task/camera/native frame ID. Missing measurements remain missing. A synthetic regression checks no fabricated values and no cross-frame routing. No new model run, fitting, training or camera fusion was performed.

| Method | All four reference components available | All four exact on all reference observations |
|---|---:|---:|
| Archived full_base | 6,643/10,072 (66.0%) | 524/10,072 (5.2%) |
| Expanded | 9,885/10,072 (98.1%) | 4,364/10,072 (43.3%) |
| Blend | 9,885/10,072 (98.1%) | 4,524/10,072 (44.9%) |
| Consolidated candidate | 9,885/10,072 (98.1%) | 4,599/10,072 (45.7%) |

| Candidate component | Coverage | Exact category agreement among scored | Elevated component detection across all reference observations |
|---|---:|---:|---:|
| Upper-arm elevation | 98.7% | 83.4% | 94.5% |
| Bilateral mean elbow flexion | 99.0% | 79.7% | 79.0% |
| Trunk inclination | 100% | 81.4% | 98.3% |
| Knee flexion | 100% | 87.7% | 74.5% |

2,982 of 9,885 fully observed candidate frames under-classified one or more component categories. These are base component proxies, not completed ergonomic scores. The routing choice is retrospective using this cohort; the comparison is descriptive, not a newly independent validation. The separate seqarm evidence for improved elbow scoring cannot be joined with this cohort by ID; do not claim its 90.1% bilateral band agreement as the integrated engine performance.

## Deployment gate and next work

* **Keep fixed:** single-camera video, offline CPU Windows, no additional hardware or subscription, no mandatory manual pose review. No new custom model training in this consolidation.
* **Avoid:** new unverified wrappers, fresh broad model downloads, universal angle MAE requirement disconnected from assessment outcomes, cross-camera evidence relabeled as single-camera.
* **Recover:** exact inference assets and signatures for the historical candidate. COMFI version 4's dataset record is CC BY 4.0 (https://zenodo.org/records/17223909). That does not itself clear the pretrained pose-estimator weights. The historical expanded/blend/seqarm paths depend on RTMW3D-related assets and require checkpoint-level license/provenance verification before commercial deployment. Do not create production dependencies with unresolved permissions.
* **Validate:** match existing candidate predictions and scoring inputs using a common independent set of complete reference ergonomic assessments; do not tune on these historical subjects. Evaluate final action-level agreement, higher-risk under-classification, coverage and latency on target CPU. Development QA with reference labels is not a user review feature. Missing or unsupported inputs must not become favorable numeric results. An automatic insufficient-measurement outcome is not human sign-off; it does limit which recordings the system can actually score.

This is an explicit stopped experimental candidate, not a claim that production ErgoBuild is ready. No production files were modified.

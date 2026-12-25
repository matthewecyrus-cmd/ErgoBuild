# Locked ergonomic outcome evaluation — validation only
The supplied ergobuild_validation_harness.zip contains a demo and evaluator, not assessment reference data. Its demo prints promote=False (false elevation 23.53%, outside its proposed 15% gate). Counterexamples: 200 correct predictions among 500 reference frames (60% missing) pass; an all-low cohort passes with claimed 100% elevated recall despite no elevated cases; camera omitted from join, causing one camera's reference score to overwrite another's. No baseline comparison, no verification of training/tuning subject exclusions, and one elevated threshold conflates assessment families. Do not use its promotion flag.

## Actual data
Read the exact historical CSV exported in the preceding audit (SHA-256 411abfdcb90ad5f41a0462f7af7eeb072a4e73cf54639bc0cb8c035dcd26c1fb). 40,288 component observations, 10,072 frame-views, four subjects. Repeated frames and cameras do not constitute independent participants. No fitting. Same frozen baseline and residual candidate. Every measurement ID preserved.

| Base component | Baseline exact % | Candidate exact % | Baseline elevated recall % | Candidate elevated recall % | Candidate worst-subject elevated recall % |
|---|---:|---:|---:|---:|---:|
| Left elbow | 74.80 | 75.05 | 70.62 | 70.90 | 66.64 |
| Right elbow | 73.06 | 73.68 | 68.39 | 69.46 | 60.78 |
| Left knee | 92.52 | 92.52 | 81.18 | 81.18 | 65.78 |
| Right knee | 89.92 | 89.92 | 76.14 | 76.14 | 55.01 |

No within-one score metric for component categories, because every binary elbow category difference is at most one. No grand-score or release claim. Full JSON records aggregate, individual subject, camera and recording metrics with missing predicted reference-high and reference-low counts, precision and all-reference denominators.

## Full independent gate contract
Use distinct reference and prediction CSVs; both use exact ID columns: subject_id, recording_id, camera_id, frame_id (canonical nonnegative integer), score_type (RULA or REBA). References additionally require ref_score, predictions baseline_score and candidate_score. Reference is left-joined to predictions; blank scores and absent prediction rows remain missing. Duplicates, malformed rows, unknown prediction IDs, noninteger and out-of-range scores rejected. Camera IDs cannot overwrite another view. RULA action bands use ranges 1–2, 3–4, 5–6, 7 and REBA bands 1, 2–3, 4–7, 8–10, 11–15 (see Cornell's RULA worksheet https://www.ergo.human.cornell.edu/Pub/AHquest/curula01.pdf and Ayvaz et al. Table 1 https://pmc.ncbi.nlm.nih.gov/articles/PMC10686032/). Elevated decision cutoff must be explicitly declared for each method.

Manifest (freeze its SHA before inspecting candidate test results) must include reference_sha256, reference_kind (= independent_full_assessment), reference_provenance, frozen_baseline_id, frozen_candidate_id, development_subjects, holdout_subjects, schemes. Each key in schemes must be RULA or REBA and include the following policy fields:
- elevated_score (integer cutoff)
- min_subjects, min_frames, min_subject_high, min_subject_low (positive integer support requirements)
- min_coverage_pct, min_exact_pct, min_within_1_pct, min_action_agreement_pct, min_elevated_recall_pct, max_false_elevated_pct
- max_recall_regression_pp, max_exact_regression_pp, max_false_elevation_regression_pp

The aggregate and every subject must pass; no automatically passing undefined recall or false-elevation rate. Require each method's full declared subject roster and complete baseline. Unknown class support is a hold. The policy percentages are intended-use choices, not adopted normative thresholds. No default such as the supplied 80%/75% becomes a user-approved release standard. The manifest is a hash-locked declaration, not proof of independence: verify actual provenance, model signatures and scoring protocol, legal weights, target CPU runtime separately. Even passing statistical checks cannot auto-promote code.

Reproduce:
```sh
python -m unittest discover -s scripts -p test_measurement_outcome_gate.py -v
python scripts/measurement-outcome-gate.py --historical /path/to/ergobuild_locked_retrospective_component_scores.csv --sha256 411abfdcb90ad5f41a0462f7af7eeb072a4e73cf54639bc0cb8c035dcd26c1fb --out docs/measurement-outcome-historical.json
python scripts/measurement-outcome-gate.py --refs refs.csv --preds preds.csv --manifest locked_policy.json --manifest-sha256 HASH_PREDECLARED_BEFORE_EVALUATION --out independent_report.json
```

The new ZIP provides no independent references. Public-source triage: UW-IOM (20 participants; https://data.mendeley.com/datasets/xwzzkxtf9s/3) and authors' MTL-ERA paper (https://openaccess.thecvf.com/content/WACV2021/papers/Parsa_A_Multi-Task_Learning_Approach_for_Human_Activity_Segmentation_and_Ergonomics_WACV_2021_paper.pdf) offer video and separately generated smoothed skeleton-derived REBA targets, not expert integer grand-score labels. Useful separate proxy benchmark only after alignment/permissions and exact frozen inference are verified. Assembly-task RULA study with 4,729 expert-labeled postures (https://pmc.ncbi.nlm.nih.gov/articles/PMC9692452/) states data are available by request, not a verified public download. sustAGE (https://zenodo.org/records/7043787) provides MURI labels, not interchangeable RULA/REBA. No claim that these data have been downloaded or used. No new camera, infrastructure or ongoing human review feature required for this evaluator. Independent development QA is a separate issue from end-user workflow.

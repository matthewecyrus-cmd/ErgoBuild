# Pixel evidence and same-view arm router experiment

Branch: validation/pixel-evidence. Production and frozen baseline branches untouched.

## Fixed comparison and data lineage

- Extraction [run 51811284224](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/51811284224): CPU OpenCV only. Uses existing COMFI person/hand landmark arrays, no new neural checkpoints. Twelve SideOverhead camera recordings requested, four development subjects (3361, 4162, 4216, 4279) and two previously inspected independent subjects (4801, 4827), cameras 0 and 2 independently. No other tasks or videos are pulled. The range reader verifies CC BY 4.0 on the selected COMFI records before extracting video ZIP members, deletes each temporary clip, retains only numerical descriptors with native frame IDs and SHA-256 manifests.
- Inputs: dev trajectories-C-1 (17259808373), arm-C-1 (17269549785), independent-4801 (17270374341), independent-4827 (17271891985).
- Reference and predictions: dev-loo-results 17702419806, geometry-targets 17271531422; arm-evaluation-results 17704960786, independent-reference 17272089170. No historical cross-camera fused result is used.
- The evaluator fits a fixed logistic model on development disagreement frames only, comparing the exact same procedure using geometrical features alone and the addition of actual image appearance and forward/backward flow residuals. It preserves unanimous candidates; on disagreement it can select only a real candidate angle in its predicted posture category. Testing is on the two historical independent subjects, not a previously unseen new validation cohort.
- Run `python scripts/pixel_evidence.py --selftest` and `python scripts/evaluate_pixel_evidence.py --selftest`. Extract the two pixel-evidence artifacts, and the four reference and prediction artifacts separately. Run:
```bash
python scripts/evaluate_pixel_evidence.py \
  --dev-features path/to/pixel-evidence-dev \
  --dev-predictions path/to/dev-loo-results \
  --dev-reference path/to/geometry-targets \
  --eval-features path/to/pixel-evidence-eval \
  --eval-predictions path/to/arm-evaluation-results \
  --eval-reference path/to/independent-reference \
  --out pixel-evidence-report.json
```
Requires numpy and scikit-learn. The extraction workflow pins numpy, OpenCV headless, and remotezip and uses the existing range-only COMFI reader. COMFI attribution: Chalabi et al., COMFI v4/v5, https://zenodo.org/records/17223909 and https://zenodo.org/records/18163808. Data transforms are original numeric feature extraction and reference-based research benchmarking.

## Gemini router independent result

See `hybrid-router-evidence.json` for the actual matched component replays on both cohorts. `hybrid-arm-policy.json` stores the two distinct fitted development policies. `scripts/hybrid_arm_candidate.py` replays their exact same-view logic with no external dependencies; matched all 5454 evaluations for each arm to the submitted Gemini v1 router within numerical precision.

On historical independent arm observations, either-elbow elevated-posture detection improved 93.98% to 95.24% (269 to 213 misses), exact either-elbow agreement 92.65% to 93.36%, false elevated 13.44% to 15.17%. Simultaneous exact per-side agreement rose 78.60% to 80.25%. Bilateral mean category agreement regressed 90.12% to 87.81%; do not promote this router as a blanket improvement. The four-subject full-body replay also shows tradeoffs, not zero regression. The direct knee classifier is categorical and cannot be used as a degree-valued estimator.

## Release posture

These are base posture component experiments, not complete RULA/REBA assessments. No neck/wrist, force, coupling or duration validation. Existing estimator checkpoint rights and production CPU throughput remain unresolved; the new pixel code adds no learned checkpoint. No commercial clearance or deployability claim. Independent new participants required before deployment.

## Completed pixel extraction and test

Actions run 51811284224 produced dev artifact 17857919949 (8 recordings) and eval artifact 17858646736 (4 recordings). Both manifests verify CC BY 4.0 record metadata for versions 4 and 5; all 12 NPZ SHA-256 values verified locally. No images or videos retained. Actual results are in `pixel-evidence-report.json`. The 4-development-subject fixed model and two-subject historical evaluation use 2801 training disagreement side-observations and 3530 evaluation frame/view observations, 7060 individual elbow observations. The model added 132 image-derived features (97.73% finite on eval) to the same 80 geometry/prediction features.

| SideOverhead metric | Frozen seqarm | Geometry-only selector | Pixel-augmented selector |
|---|---:|---:|---:|
| Both arms pooled category agreement | 87.76% | 85.62% | 85.72% |
| Both arms pooled elevated recall | 84.35% | 82.66% | 82.22% |
| Right elbow exact category agreement | 84.84% | 81.30% | 81.93% |
| Right elbow elevated recall | 76.73% | 71.21% | 72.49% |
| Bilateral mean exact category agreement | 89.86% | 90.68% | 90.68% |
| Either elbow elevated recall | 93.23% | 93.87% | 93.01% |
| Either elbow false elevated | 10.85% | 14.08% | 12.11% |
| Either elbow misses | 191 | 173 | 197 |

Result: pixel features did not improve the relevant individual-arm metrics over the frozen baseline or reliably improve the matched geometry-only comparator. Do not promote this image selector. Preserve the per-side router result above as a separate research candidate; do not mix metrics or cohorts. No claim that all possible image-based approaches are ruled out.

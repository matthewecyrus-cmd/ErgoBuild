# DAViD Base: short COMFI depth comparison

Run: [51707340487](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/51707340487) (success)
Frozen predictions artifact: 17817856404; comparison evidence artifact: 17817562147.

Scope: subject 1012, Crouching and SideOverhead, camera 0 and 2 independently.
Ten equal-duration-bin midpoint native frame IDs per recording, 40 frames total.
The original 10-Hz cached MediaPipe tracks retain native 40-Hz frame indices.
No reference data was used until DAViD predictions were frozen. Only four video ZIP
members were extracted. Exact CPU-tested Base checkpoint SHA-256:
`c8dc49821c95f7ab56a30150e58eba989b1d67ce988d11f083dc7350c54b883b`.

All 40 inferences completed; 60/80 possible limb-segment observations (75%)
were paired and visible at the existing 0.65 threshold. 57 paired segments
had a reference camera-axis depth difference of at least 10 mm in magnitude.
Depth ordering is not elbow-angle accuracy.

| Method | Correct depth direction | Raw depth correlation | Median 2-component depth-vector direction error (not an anatomical angle) | Median relative residual with positive per-frame oracle scale |
|---|---:|---:|---:|---:|
| DAViD raw | 23/57 (40.35%) | -0.482 | 139.33° | 100.00% |
| DAViD globally reversed (post-hoc sensitivity only) | 34/57 (59.65%) | +0.482 | 40.67° | 65.13% |
| MediaPipe world Z | 52/57 (91.23%) | +0.749 | 28.12° | 47.12% |
| MediaPipe image Z | 47/57 (82.46%) | +0.731 | 37.80° | 61.24% |

| Recording | Paired segments | Strong segments | DAViD raw | DAViD reversed | MediaPipe world |
|---|---:|---:|---:|---:|---:|
| Crouching cam 0 | 20/20 | 20 | 8/20 (40.0%) | 12/20 (60.0%) | 20/20 (100.0%) |
| Crouching cam 2 | 20/20 | 18 | 6/18 (33.3%) | 12/18 (66.7%) | 16/18 (88.9%) |
| SideOverhead cam 0 | 6/20 | 6 | 2/6 (33.3%) | 4/6 (66.7%) | 6/6 (100.0%) |
| SideOverhead cam 2 | 14/20 | 13 | 7/13 (53.8%) | 6/13 (46.2%) | 10/13 (76.9%) |

The original comparison applies Microsoft runtime's documented raw-depth
convention. Global inversion is a post-reference sensitivity analysis based on
the exact same frozen outputs, not a newly validated correction or a fitted model.
Even granting it, DAViD does not beat MediaPipe on pooled direction agreement or
relative depth-vector consistency. A positive oracle scale is supplied by reference
only for the ratio/magnitude diagnostic, not an available estimator; pooled raw
correlation is descriptive because per-frame scale can vary.

Decision: Do not integrate this DAViD surface-depth sampling approach into production
based on this evidence. It is a small, previously examined one-subject probe,
not a product accuracy certification or proof that all monocular image-depth
methods fail. DAViD predicts surface, not anatomical joint-center depth; landmark
reprojection errors and low visibility can also limit the comparison. Its
pretrained backbone initialization provenance remains undocumented.
No elbow-angle MAE, P90, RULA or production accuracy claim was made.

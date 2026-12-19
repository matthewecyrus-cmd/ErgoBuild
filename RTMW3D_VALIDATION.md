# RTMW3D experimental branch

[Expanded arm training and replay](validation/EXPANDED_ARM_TRAINING.md) • December 19, 2026. Adding 24 training videos lowered errors on both transfer groups. Only one additional recording passed all three angles. The original pooled pass is preserved by the offline review candidate. Production remains unchanged.

[Frozen COMFI transfer checks](validation/FROZEN_ARM_TRANSFER.md) • December 19, 2026. The pooled pass did not transfer to new viewpoints or activities. None of 24 new recordings passed all three angles. Automatic release remains blocked.

[Single-camera COMFI arm results and replay](validation/SINGLE_ARM_REVIEW.md) • December 19, 2026. All three measures passed in the pooled two-person exploration. The eight-person comparison failed. Release remains blocked.

## Right-arm tracking comparison • December 19, 2026

**Neither right-arm measurement passed.** Single-camera offline review estimates improved in both views on the four matched recordings. All 18,412 external samples remained withheld from automatic scoring. All 5,454 earlier COMFI predictions and all left-elbow estimates were unchanged. This exploratory REHAB24-6 exercise comparison used the same familiar participants as below. Several alternatives were examined on these recordings. It cannot establish independent accuracy.

[Scoring results by participant](validation/arm-consensus.json) · [Estimator](scripts/arm_consensus.py) · [Diagnostic only](validation/selector-diagnostic.json)

| View | Measurement | Previous MAE | New MAE | P90 | Review coverage | Band agreement |
|---|---|---:|---:|---:|---:|---:|
| 17 | Right elbow | 6.30° | 6.21° | 13.03° | 100% | 99.86% |
| 18 | Right elbow | 9.58° | 8.05° | 18.35° | 99.86% | 99.86% |
| 17 | Right upper arm | 14.96° | 14.90° | 37.69° | 95.29% | 78.44% |
| 18 | Right upper arm | 32.11° | 28.74° | 127.54° | 99.51% | 72.51% |

The matched set contains 3,488 frames per view with 3,290 defined reference pitch angles. No additional frames were removed. Each view uses its own three image tracks. For a hidden elbow in the left-facing view, the estimator uses a lower quartile of projected bends and limits depth influence. A wrist near or above the shoulder constrains the projected elbow direction using an equal-length planar approximation. That approximation can fail when the arm points toward the camera or the wrist is misidentified. In other views, disagreement between the two 3D passes reduces their weight in elbow flexion. The forward component of upper-arm pitch uses a longer smoothing window.

Including the five recordings with a one-frame discrepancy gave elbow and pitch MAEs of 7.22° and 15.97° in view 17 and 9.00° and 26.74° in view 18. Individual elbow MAE worsened for four people in view 17 and one in view 18. View 17 pitch P90 across nine people rose slightly from 42.48° to 42.50°. A longer-window swing-plane estimate also reduced some average errors at the expense of matched pitch P90, so it was excluded.

### What a perfect selector could achieve

For diagnosis only, we used reference angles to choose the closest available angle per frame from the original motion method, occlusion revision, current estimator and both individual 3D passes. Elbows also had three length-weighted image estimates. We retained only the lowest errors needed for 95% coverage within the original prediction mask. This deliberately optimistic calculation cannot be deployed or counted as a validation result. No reference selection or trimming enters the actual scores above.

| Matched set | Best possible elbow MAE / P90 | Best possible upper-arm MAE / P90 |
|---|---:|---:|
| 17 | 2.37° / 5.81° | 10.86° / 30.65° |
| 18 | 2.50° / 5.76° | 19.11° / 60.47° |

In 1,013 view 17 frames and 1,115 view 18 frames every available pitch candidate missed by over 10°. Switching among these candidates cannot meet the pitch limits. A new estimate of arm direction is needed. The elbow figures indicate room for better selection, with no guarantee of an achievable pass. These bounds only apply to the enumerated estimates and masks.

Run from the same data directory as the occlusion comparison with arm-occlusion.json present. The diagnostic runs separately after scoring.

```sh
python scripts/score_consensus.py
python scripts/verify_consensus.py
python scripts/selector_diagnostic.py
python -m unittest discover -s scripts -p 'test_arm*.py'
python -m unittest discover -s scripts -p 'test_occlusion.py'
```

## Right-arm occlusion review • December 19, 2026

**The left elbow passed in both views for this exercise. Both right-arm measurements remain below target.** Only offline review changed. The guard withheld all 18,412 external samples from automatic scoring. All 5,454 previously scored COMFI predictions were identical. This is a noncommercial research comparison on familiar REHAB24-6 recordings. We compared several rules on these recordings, so independent validation remains outstanding.

[Per-person results](validation/arm-occlusion.json) · [Estimator](scripts/occlusion_review.py) · [Contrast comparison](validation/contrast-ablation.json)

The primary comparison uses the same four equal-length recordings per view as below, with 3,488 sampled frames each. Each estimate uses a single camera. Coverage and agreement apply to review estimates. The gates remain MAE ≤5°, P90 ≤10°, coverage ≥95% and band agreement ≥85%.

| View | Measurement | Prior MAE | Revised MAE | P90 | Coverage | Band agreement |
|---|---|---:|---:|---:|---:|---:|
| 17 | Left elbow | 2.97° | 2.97° | 7.18° | 100% | 100% |
| 18 | Left elbow | 4.21° | 4.21° | 8.87° | 99.86% | 99.71% |
| 17 | Right elbow | 6.30° | 6.30° | 13.08° | 100% | 99.86% |
| 18 | Right elbow | 10.64° | 9.58° | 19.62° | 99.86% | 98.97% |
| 17 | Right upper arm | 14.96° | 14.96° | 38.07° | 95.29% | 78.41% |
| 18 | Right upper arm | 37.75° | 32.11° | 136.27° | 99.51% | 71.23% |

For short low-visibility conflicts between projected and depth-based elbow flexion, the estimator interpolates only the projected component between finite anchors at most one second apart. For a raised hand and poorly visible right elbow in a left-facing side view, it checks the shoulder-to-elbow direction in three image tracks and keeps the larger absolute pitch. This approximation can overstate flexion or confuse forward and backward movement. Missing estimates stayed missing. Upper-arm pitch had 3,290 usable reference samples per view after the existing near-singularity check.

Across all nine participants, including five with a one-frame length discrepancy, camera 18 right-elbow MAE fell from 10.91° to 9.90° and right upper-arm MAE from 33.13° to 29.96°. Eight and seven people respectively improved in MAE. The others were unchanged. Camera 17 predictions did not change. The left elbow had limited movement during this exercise.

We also tested a requirement for overhead image contrast using a recording median and neighboring frames ±0.2 seconds apart. Camera 18 upper-arm MAE was 32.15° with it and 32.11° without it on matched recordings. Camera 17 was unchanged. The default omits this requirement.

Run from the validation data directory with the previous track files, reference files, COMFI inputs and arm-motion-review.json present. Adjust the scripts path for the checkout.

```sh
python -m unittest discover -s scripts -p 'test_arm*.py'
python -m unittest discover -s scripts -p 'test_occlusion.py'
python scripts/score_occlusion.py
python scripts/verify_occlusion.py
# Optional after unpacking the temporal-18 artifact under contrast/
python scripts/contrast_ablation.py
```

## Motion-based review across two views • December 18, 2026

**Left elbow review estimates passed the pooled limits in each view. Both right-arm angles failed. Automatic scoring remains blocked for all 18 external recordings.** These are offline measurements in a research evaluation. No browser or production release changed.

[All scores and visibility flags](validation/arm-motion-review.json) · [Review estimator](scripts/arm_motion_review.py) · [Camera 18 extraction](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50432475960) · [Scoring](scripts/score_arm_motion.py)

This extends the REHAB24-6 noncommercial check documented below. Camera 17 informed the design. We saved the estimator and scoring code before evaluating camera 18 on the same nine people and movements. Each run used only its own video. This tests sensitivity to viewpoint on familiar movements. It provides no new participants. Each view contains 9,206 sampled frames. The primary comparison uses 3,488 frames per view from four equal-length video and reference pairs.

| View | Measurement | Previous review MAE | Motion MAE | P90 | Review coverage | Band agreement |
|---|---|---:|---:|---:|---:|---:|
| 17 | Left elbow | 7.41° | 2.97° | 7.18° | 100% | 100% |
| 18 | Left elbow | 5.87° | 4.21° | 8.87° | 99.86% | 99.71% |
| 17 | Right elbow | 7.73° | 6.30° | 13.08° | 100% | 99.86% |
| 18 | Right elbow | 14.89° | 10.64° | 22.19° | 99.86% | 97.67% |
| 17 | Right upper arm | 15.85° | 14.96° | 38.07° | 95.29% | 78.41% |
| 18 | Right upper arm | 37.69° | 37.75° | 143.19° | 99.51% | 67.93% |

Left elbow MAE was also 2.99° and 4.60° in the nine-person sensitivity analysis. The activity involved little left elbow flexion. The high band agreement cannot establish performance across other posture bands. The camera 18 right upper-arm mean error increased slightly. Several side-view sequences had conflicting arm tracks. For camera 18, neither MediaPipe pass consistently located the right shoulder, elbow and wrist together at visibility ≥0.5 on 2,518 of 3,488 frames. Camera 17 had four such frames. Warnings do not remove frames from scoring.

The elbow estimate scales the projected bend by the shorter normalized segment fraction, then combines it with smoothed 3D flexion. The upper-arm estimate filters the forward component before angle calculation and checks for unstable projections. The new motion_screen entry point keeps the original automatic results for supported recordings. Otherwise it returns manual review cues and empty automatic output. Review availability above is separate from automatic coverage, which was zero on both external views.

All eight unit tests passed. Replay verified unchanged outputs over the 5,454 prior COMFI samples and no automatic scores on either external view. To reproduce, use the prior research/ and reference/ files below and place the [camera 18 workflow](.github/workflows/alternate-arm-view.yml) outputs in alternate/. Research artifacts expire after one day. No video or optical data is committed.

```bash
python scripts/test_arm_support.py
python scripts/test_arm_motion.py
python scripts/score_arm_motion.py
python scripts/verify_motion_review.py
```

## External arm check • December 18, 2026

**Release blocked.** The frozen COMFI model gave large errors on a different movement and optical skeleton. An experimental screening rule flags these recordings for manual review. Automatic coverage under that rule is zero on this external sample. No production code or fitted angle model was changed.

[External metrics](validation/external-arm-results.json) · [Screening results](validation/external-guard-results.json) · [Frozen hashes](validation/external-lock.json) · [Scoring code](scripts/external_arm_score.py) · [Screening code](scripts/arm_support.py)

Noncommercial research evaluation using [REHAB24-6](https://doi.org/10.5281/zenodo.13305826) by Andrej Černek, Jan Sedmidubsky, Petra Budikova, Miriama Jánošová and Lukáš Katzer (2024), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes include frame sampling, single-camera landmark extraction, derived joint angles and aggregate errors. External recordings and reference positions were excluded from model fitting. Only evaluation code, hashes and aggregate results are retained here. This research check grants no commercial data rights.

### What transferred

Selected the first Exercise 1 recording for each of nine participants from Camera 17 before inference. Models used the same 10 Hz sampling rate as COMFI. Each video was scaled and centered in a 1280 × 720 frame. Replaying four configurations on the previous twelve COMFI videos matched all 65,448 estimates exactly. New predictions were frozen at commit f3af0cc9d33a84ad7bbaa878ec60ee291130e25d before obtaining the aligned optical skeletons for scoring.

Four recordings (PM_000, PM_012, PM_032, PM_039) had identical video and reference counts, totaling 3,488 sampled frames. Five optical streams contained one additional source frame. Their alignment was not assumed exact. The separate 9,206-frame sensitivity analysis pairs equal indices from zero without optimizing a time shift. The dataset provides synchronized streams. Count checks alone cannot establish subframe alignment.

| Exact-length subset | Frozen MAE | P90 | Raw 3D MAE | Review cue MAE |
|---|---:|---:|---:|---:|
| Left elbow | 37.22° | 41.47° | 13.30° | 7.41° |
| Right elbow | 45.09° | 65.06° | 10.67° | 7.73° |
| Right upper arm, sagittal | 37.80° | 122.19° | 15.85° | 15.85° |

The arm, forearm and hand segment origins represent shoulder, elbow and wrist respectively. Upper leg origins locate the hips. The cross product of the shoulder axis and downward trunk axis is oriented using the toe directions. Elbow flexion is zero when straight. The sagittal angle requires projection magnitude ≥0.15. This leaves 3,290 defined upper-arm references in the exact-length subset. Raw and review upper-arm angles were available on 3,156 of those frames. Joint-center conventions differ between optical skeletons. These results test transfer across exercise, camera and reference system together and do not isolate the contribution of any one difference.

The lowest sampled training reference elbow flexion was 23.10° on the left and 20.69° on the right. The external median was about 14° and 13° respectively. The learned model overestimated flexion. Applying the proposed elbow offset still gave 36.74° and 43.38° MAE. A fixed offset is inadequate.

### Experimental safeguard

After reviewing the external results, we tested a recording-level check using only video features from COMFI to set its numerical boundary. It compares arm directions, projected and 3D elbow flexion and arm elevation percentiles to the nearest training trial. The limit is the 95th percentile of distances to a different training person. All nine external recordings exceeded it. None of the 12 recordings from the last two COMFI participants did. This is exploratory and requires validation on new recordings. Passing this check cannot certify an angle.

Flagged recordings return empty automatic estimates. Review cues blend projected and 3D elbow angles according to projected segment lengths and retain the raw 3D sagittal estimate when defined. The cues still fail accuracy requirements and do not count toward coverage. This check is offline and has not been enabled in the browser.

### Reproduction

Use the COMFI models from the previous section. [Camera 17 extraction](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50424423587) and the [download retry](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50424612154) produced research/ tracks. [Optical references](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50425552393) produced reference/. Temporary artifacts have one-day retention. To regenerate, use the trial list in the external-arm-video workflow and the published data under its terms. Keep the original manifest in validation/ intact. The score script verifies local model and prediction hashes and recomputes the metrics independently. Different numerical environments can change file hashes.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/external_arm_predict.py
cmp external-lock.json validation/external-lock.json
python scripts/external_arm_score.py
python scripts/test_arm_support.py
python scripts/external_arm_guard.py
```

## Arm validation and transfer check • December 18, 2026

**No tested version cleared all three angles on both groups.** The reference check on the final two COMFI participants was completed. The earlier seven passing angles were outside this three-angle experiment and were not independently revalidated. No browser or production code was changed.

[Locked predictions manifest](validation/arm-lock.txt) · [Original two-person results](validation/independent-scores.json) · [Original eight-person standalone scores](validation/standalone-scores.json) · [Earlier development blend](validation/development-scores.json) · [Two-person comparison](validation/arm-comparison-all.json) · [Eight-person comparison](validation/arm-comparison-loo.json) · [Gate failures](validation/arm-gate.json)

The standalone estimator used only one camera per trial, with both camera views scored separately. Training excluded each evaluated person. The eight-person development scores cover 21,042 frames and use 15 other participants for each fit. The two new people (4801 and 4827) contributed 5,454 frames in 12 recordings, scored with models trained on the original 16. Simultaneous camera views are correlated. Frame counts cannot substitute for participant counts. All three targets had 100% prediction coverage on available standalone references. The eight-person set has 21,020 defined right upper-arm references. The previous development blend used earlier model outputs and different availability masks, so compare like for like using the standalone scores.

### Frozen results

Only the frozen configuration was committed before retrieving the last two participants’ reference angles. Its three prediction files matched the SHA-256 manifest. The audit independently recalculated errors and posture bands.

| Angle | Eight-person MAE / P90 | Two-person MAE / P90 | Two-person band agreement | Two-person result |
|---|---:|---:|---:|---|
| Left elbow | 5.05° / 10.78° | 4.57° / 8.90° | 90.28% | Pass |
| Right elbow | 5.27° / 11.58° | 5.28° / 11.30° | 87.28% | Fail |
| Right upper arm, sagittal | 5.24° / 11.94° | 5.98° / 12.39° | 89.31% | Fail |

### Exploratory changes after reference review

The elbow mean minus 1° reproduced the proposed right elbow pass on two people (4.57° MAE, 9.81° P90). It worsened the eight-person result to 5.62° and 12.30°. A torso-relative network and boosted trees were added for comparison. A range correction chosen after inspecting the two-person errors brought their right upper arm to 4.40° and 9.69°. The same correction worsened that angle on the earlier group to 6.61° and 13.72°. The range experiment is retained solely to demonstrate this failure to generalize.

The left-only revision combines the sequence, compact and torso-relative models with a bounded 1° correction. Its MAE and P90 fell to 4.91° and 10.44° on eight people and 4.21° and 8.46° on two. It still misses the earlier P90 limit. All comparisons preserve the frozen standalone masks. Each of 1,620 angle summaries across six configurations was checked by a second metric implementation. There are no remaining unseen participants in this COMFI set. Future independent verification requires additional participants. The pooled limits remain MAE ≤5°, P90 ≤10°, coverage ≥95% and posture-band agreement ≥85%.

### Replay

Start with the completed palm pipeline below. Extract artifact 17271531422 from [training geometry](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50397873340) to geometry/. Extract 17270374341 from [4801](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50398280375) and 17271891985 from [4827 retry](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50398516335) into independent/ retaining arms/ and tracks/. Extract 17272089170 from [reference extraction](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50400343854) into blindref/. These artifacts have limited retention. The 4827 retry used only the archive containing that participant after an unrelated archive returned HTTP 403. Local scoring used NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Floating-point and library differences may prevent exact hash reproduction. Preserve the committed manifest on mismatch.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
people="3361 4162 4216 4279 4509 4612 4665 4687 all"
python scripts/sequence_arm.py $people
python scripts/limb.py $people
python scripts/compact_arm.py
python scripts/compact_arm.py independent all
for script in seqarm-replay limb-replay; do
  python scripts/$script.py . loo
  python scripts/$script.py independent all
done
python scripts/arm-predict.py
cp validation/arm-lock.txt .
awk '{print $3"  "$1}' arm-lock.txt | sha256sum -c
python scripts/score-arms.py development
python scripts/score-arms.py independent
python scripts/arm-audit.py
for mode in all loo; do
  python scripts/arm_axis.py $mode
  python scripts/arm_trees.py $mode
done
python scripts/arm_compare.py
python scripts/arm_gate.py left_revision
```

The last command intentionally returns status 1 while any required pooled check fails. Run it with a configuration name to inspect the corresponding failures. The gate checks benchmark performance only. A post-hoc pass would still need fresh validation.

## Single-camera arm measurements • December 18, 2026

[Trial and group scores](validation/palm-final.json) · [Model comparisons](validation/palm-ablation.json) · [Extraction run](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50390577993) · [Independent metric audit](scripts/check-palm.py)

Seven of ten angles pass the pooled development checks. The equal-angle mean absolute error fell from 4.680° to 4.487°. Mean coverage stayed at 99.65%. Each knee, elevation and trunk prediction stayed identical on every frame. The audit independently recomputed both methods across 66 groups and ten angles from the reference files. All 1,320 summaries matched.

| Measurement | Prior MAE | MAE | P90 | Coverage | Band agreement | Pooled result |
|---|---:|---:|---:|---:|---:|---|
| Left elbow | 5.77° | 5.18° | 11.05° | 99.91% | 85.58% | Fail |
| Right elbow | 6.24° | 5.62° | 12.39° | 99.36% | 85.43% | Fail |
| Left upper arm, sagittal | 5.14° | 4.84° | 9.98° | 99.45% | 85.40% | Pass |
| Right upper arm, sagittal | 6.05° | 5.63° | 12.68° | 99.18% | 84.36% | Fail |

Each angle requires MAE ≤5°, P90 ≤10°, coverage ≥95% and band agreement ≥85% where defined. Left upper arm cleared P90 by only 0.015°. Its crouching MAE remained 5.97°. SideOverhead MAE remained 5.90° and 6.84° for the elbows and 6.54° for right upper arm. Seven participant averages improved. Participant 4687 worsened from 5.247° to 5.258°, including a left elbow increase from 5.41° to 6.04°. These results do not establish release readiness.

### Scope and reproducibility

The second detector tracked the arms and hands from the same single camera for each of 96 videos. Each fold trained on 12 people and scored four others. The evaluation covers the same eight people, 48 trials and 21,042 frames as the spatial analysis. This offline experiment uses future frames and full-trial statistics. We compared models and selected weights after reviewing development scores. Independent participants and browser testing are still required.

The first network and trees use hand orientation, projected segment lengths, detector differences and temporal changes. The motion network adds trial-relative length changes, direction and velocity. Both elbows use 20% prior and 40% from each network. Left upper arm averages prior, trees and first network. Right upper arm uses 50% prior and 25% from each network. Missing tracking falls back to the prior. No missing baseline output is filled. The replay rebuilds feature inputs from the prediction archives and checks them against cached training features before scoring.

Complete the spatial run below first. Extract the four arm archives into arms/ from run 50390577993 (A 17271046937, B 17269857867, C 17269549785, D 17269737036). All four report the same ONNX SHA-256 `8cfecfc2226d8e14b510c2fd28442226c518b4d60690535753187877411d4005`. These artifacts expire. Refit locally using the same environment as the spatial run.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/palm.py
python scripts/palm-fit.py
python scripts/palm-motion.py
python scripts/palm-score.py
python scripts/palm-final.py
python scripts/check-palm.py
```

## Single-camera landmark trajectories • December 18, 2026

[Complete scores for 48 trials and pooled groups](validation/spatial-final.json) · [Video extraction](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50370235837) · [Replay](scripts/spatial-replay.py) · [Audit](scripts/check-spatial.py)

The candidate reduced equal-angle mean absolute error from 5.204° to 4.680° on identical opportunities, with 99.65% mean coverage and six pooled passes. All eight participant averages improved. Only trunk pitch and side bend passed in all six task/view combinations. The result is exploratory because the same participants informed model design and blending. Keep the release decision open pending new participants and end-to-end browser testing.

| Angle | Prior MAE | New MAE | New P90 | Band agreement | Pooled check |
|---|---:|---:|---:|---:|---|
| leftElbow | 6.99° | 5.77° | 12.26° | 84.4% | Fail |
| rightElbow | 7.33° | 6.24° | 13.81° | 84.0% | Fail |
| leftKnee | 4.87° | 4.35° | 9.49° | 94.4% | Pass |
| rightKnee | 5.64° | 4.92° | 9.92° | 93.4% | Pass |
| leftUpper | 5.91° | 5.14° | 10.86° | 84.3% | Fail |
| rightUpper | 6.71° | 6.05° | 13.83° | 84.3% | Fail |
| leftElevation | 4.31° | 4.31° | 9.12° | N/A | Pass |
| rightElevation | 4.72° | 4.46° | 9.63° | N/A | Pass |
| trunkPitch | 3.25° | 3.25° | 6.53° | 95.0% | Pass |
| trunkSide | 2.30° | 2.30° | 4.99° | 95.5% | Pass |

Both knees and right elevation now pass overall. Crouching right knee still averages 7.68° error (8.81° in camera 0 and 6.56° in camera 2). Participant 4687's right knee worsened from 7.80° to 8.37°. SideOverhead elbow errors remain 6.70° and 7.46°. The thresholds remain MAE ≤5°, P90 ≤10°, coverage ≥95%, and band agreement ≥85% where defined. Overall passing counts do not establish reliability for every task or person.

### Method and replay

The extraction job tracked 16 participants across 96 trial videos. It uses the original and horizontally reflected image of the same camera, restores the landmark labels and horizontal coordinates, and retains pixel coordinates, relative 3D positions and visibility. The two orientations count as one observation. Input images were sampled at 10 Hz from 40 Hz recordings. No task, camera or participant identifier enters prediction. Each fold fits on 12 participants and scores four. The two evaluation groups together cover 21,042 samples in 48 trials. The new offline models use temporal context on both sides of a frame. Earlier browser verification covered the previous correction only.

Trial-relative segment vectors, projection length, orientation disagreement, arm reach and motion supplement the earlier angle tracks. The model uses joint-specific blends, including 25% arm-specific residual estimates. The prior left elevation and trunk estimates and all availability masks remain unchanged. Label-free replay from saved inputs reproduced 209,677 estimates exactly. Independent metric code recalculated 1,320 summaries from 66 groups, ten angles and two methods.

To reproduce in the same working directory as the completed bilateral run below, extract the four trajectory archives from run 50370235837 into tracks/ (A 17261691774, B 17261355679, C 17259808373, D 17259429570). Use the Python dependencies from the bilateral run. The benchmark requires the stored inputs and fitted bundles generated by the earlier stages. GitHub artifacts have limited retention.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/spatial-fit.py prep
python scripts/spatial-fit.py forward
python scripts/spatial-fit.py reverse
python scripts/spatial-fit.py score
python scripts/vector-trees.py
python scripts/joint-policy.py
python scripts/arm-fit.py
python scripts/spatial-replay.py
python scripts/score-spatial.py
python scripts/check-spatial.py
```


## Bilateral correction experiment — December 18, 2026

[Full results](validation/bilateral-results.json) · [Fitting and evaluation](scripts/bilateral.py) · [Inference](scripts/bilateral-infer.py) · [Replay test](scripts/replay-bilateral.py)

Across 21,042 samples in 48 single-camera trials, equal-angle mean absolute error decreased from 5.578° to 5.204° at unchanged 99.65% mean coverage. Seven of eight participants improved. Participant 3361 worsened from 4.884° to 5.010°. The seven previously failing angles all improved on average, yet all seven still fail at least one pooled criterion. Left knee and right elevation P90 remained 10.68° and 10.16°. Existing thresholds are unchanged. No production deployment.

| Task | Previous MAE | Candidate MAE | Previous right knee | Candidate right knee |
|---|---:|---:|---:|---:|
| Crouching | 6.167° | 5.616° | 11.88° | 9.81° |
| Lifting | 4.597° | 4.261° | 5.38° | 4.70° |
| SideOverhead | 5.895° | 5.567° | 5.32° | 4.60° |

Crouching right elbow regressed from 5.26° to 5.57°. Right knee underestimation concentrated in deep bends. The earlier 16.78° right knee result in Crouching camera 0 for participants 4509, 4612, 4665 and 4687 decreased to 12.48° on those same samples. The reverse fold improved mean error from 5.270° to 4.942°. These are development results. Both groups informed design decisions, including which channels receive correction.

The new trees share left and right training examples with limb-relative channel ordering. Features include bilateral differences, motion over 0.2 to 1 second and trial percentiles. Right knee uses the pooled regressor, other corrected angles use a 50% blend. Ridge corrections for right sagittal angle and elevation are limited to 10°. Trunk and left elevation stay unchanged. A separate knee-only residual model worsened errors in the earlier group and was discarded.

The original eight participants supply the common training base. Each fold adds four participants and excludes the other four from fitting. Each trial uses its own camera only. Replaying the two fitted bundles without opening any references reproduced all 209,677 available estimates exactly. This is an offline Python experiment. The earlier browser parity result covers the previous correction only.

### Reproduction
Use Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Place the original eight RTMW3D-temporal-{subject}.zip files, four fresh-temporal-{rank}.zip files and the resulting blend-predictions.json in the working directory. Add locked-predictions.json from artifact 17234629522 and the four later archives as input0.zip through input3.zip in rank order (17233121497, 17233517117, 17235696055, 17232347221). Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/bilateral.py followed by python scripts/replay-bilateral.py. Load only locally generated trusted joblib files.


## Locked blend on four new participants — December 18, 2026

[Detailed results](validation/locked-blend-results.json) · [Scoring](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50306145961) · [Fourth input](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50305804553) · [Chromium replay](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50306797887)

Participants 4509, 4612, 4665 and 4687 were excluded from all earlier development and evaluation. The 24 independent single-camera analyses include two views of each task, yielding 10,072 synchronized 10 Hz samples. Views and frames are correlated. Both methods use the same observed opportunities. Equal-angle mean absolute error fell from 6.336° for the eight-participant model to 5.913° for the locked blend, a 6.7% reduction. Mean coverage was 99.64% for both. All four participant averages and all six task/view averages improved. The raw Full IMAGE mean was 16.569° on its own available estimates.

| Angle | Earlier model MAE | Blend MAE | Blend P90 | Full check |
|---|---:|---:|---:|---|
| leftElbow | 8.90° | 8.23° | 18.32° | Fail |
| rightElbow | 8.26° | 7.85° | 17.90° | Fail |
| leftKnee | 5.34° | 5.16° | 11.26° | Fail |
| rightKnee | 7.02° | 7.02° | 15.99° | Fail |
| leftUpper | 7.30° | 6.70° | 13.63° | Fail |
| rightUpper | 8.82° | 7.98° | 16.81° | Fail |
| leftElevation | 5.26° | 4.70° | 9.83° | Pass |
| rightElevation | 6.26° | 5.50° | 12.22° | Fail |
| trunkPitch | 3.68° | 3.66° | 7.25° | Pass |
| trunkSide | 2.51° | 2.32° | 5.31° | Pass |

Only trunk pitch and side bend passed in every task/view combination. Left elevation passed overall. Right knee remained unchanged by design and was especially weak during crouching at 16.78° and 11.89° MAE. This evaluation used the same dataset and laboratory setup. The experimental offline pipeline is separate from production.

Rechecking the four source hashes, unique frame IDs, reference denominators, MAEs and nearest-rank P90s reproduced all 40 summaries. Local replay from saved tree estimates matched 100,355 blend predictions within 6e-14°. The Chromium test used the earlier 24 trials and precomputed tree estimates, with maximum discrepancy 0.000009° over 109,322 predictions. It covers the JavaScript motion postprocessor only. Full browser video-to-angle performance remains unverified.


## Exploratory motion refinement — December 18, 2026

[Implementation](scripts/temporal-blend.py) · [Per-angle and subgroup metrics](validation/temporal-blend-results.json)

This experiment reuses the 10,970 samples from the completed evaluation below. The eight training participants and four scoring participants are disjoint. We chose knee handling after examining the scoring cohort, so these results are exploratory. The original evaluation remains the independent participant comparison. No production change.

Three neural networks jointly estimate ten angles using single-camera measurements, missingness, within-trial medians and motion differences up to two seconds either side. Their mean receives 35% weight and the eight-participant model receives 65%. Gaussian smoothing of the existing estimate stays within continuous valid segments. The left knee uses the unsmoothed blend. The right knee retains the existing estimate because both blend variants increased its mean error. Missing estimates stay missing.

| Equal-angle MAE | Eight-participant baseline | Candidate |
|---|---:|---:|
| All samples | 5.612° | 5.270° |
| Crouching | 5.643° | 5.379° |
| Lifting | 4.834° | 4.482° |
| SideOverhead | 5.947° | 5.584° |

The candidate retained 99.66% coverage. All four participant averages decreased, but only three pooled angles passed. Left knee MAE fell to 4.94° with P90 10.96°. Right upper-arm P90 fell from 18.07° to 15.99°. Crouching still trails the original four-participant model. Left upper-arm error during crouching increased from 6.15° to 6.80°. Participant 4216 lost the left elevation pass at 10.12° P90. These regressions warrant keeping the candidate experimental.

### Reproduction

Use the eight RTMW3D-temporal-{subject}.zip files from run 49871613388 and the four fresh-temporal-{rank}.zip archives described below. Extract the verified evidence JSON in the working directory and the expanded model from run 49922666939 under eight/. Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python scripts/temporal-blend.py with NumPy, SciPy, joblib and the training version of scikit-learn (1.5.2). Local testing used scikit-learn 1.8 with a compatibility adapter for the serialized absolute-error loss. The script checks the model digest and exact equality of all ten baseline metric summaries with the pinned run before reporting results. Training can vary across numerical libraries. The script emits temporal-weights.npz, expanded.json, blend-predictions.json and comparison.json. The standalone neural estimate averaged about 6.08° error. Smoothing alone yielded 5.562°, the uniform blend 5.316° and the smoothed uniform blend 5.311°.


## Completed four-participant evaluation — December 18, 2026

[Scoring run](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49925627475) · [Detailed results archive](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49925627475/artifacts/17058962596)

This evaluation supersedes the three-participant estimates below. Participants 3361, 4162, 4216 and 4279 were excluded from training. They contributed 10,970 synchronized samples across 24 single-camera trials. Each camera was analyzed separately at 10 Hz. These offline models use future frames. The same dataset, tasks and camera configurations were used during development. Field performance and live browser performance remain unverified.

On the frames where both methods returned measurements, raw mean absolute error was 14.94° and the primary model reached 5.40°. The primary model reached 5.99° over its broader set of available measurements. The secondary model improved nine of ten pooled MAEs relative to the primary. Left knee error increased by 0.09°. Both models pass three pooled angle checks. Across all six task and camera combinations, the primary consistently passes left elevation and trunk side bend. The secondary consistently passes trunk side bend alone. Neither meets the full release criteria.

| Task and camera | Primary mean error | Secondary mean error |
|---|---:|---:|
| Crouching 0 | 5.39° | 5.88° |
| Crouching 2 | 5.05° | 5.41° |
| Lifting 0 | 4.99° | 4.82° |
| Lifting 2 | 5.05° | 4.85° |
| SideOverhead 0 | 6.66° | 5.95° |
| SideOverhead 2 | 6.66° | 5.94° |

An independent calculation using scripts/audit-comfi-evidence.py reproduced all 30 raw, prior motion and primary angle summaries from frame predictions and reference labels. For the secondary model the archive contains aggregate results only. The audit verified pooled MAEs against task-view counts and errors and checked the pass criteria. To reproduce, save the results archive as evidence.zip and the four fresh-temporal-{rank}.zip files alongside it. GitHub artifact IDs in rank order are 17058501609, 17056247854, 17058417275 and 17060750510. Run the audit with Python 3 and assertions enabled.

The separate [development experiment](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49921482917/job/153928510257) found dense forward tracking reached 8.548° at 93.70% coverage. Dense bidirectional tracking reached 8.602° at 97.20%. Both passed one check. These development results use different participants and cannot establish an additional gain for either locked model.

| Method | Equal-angle mean MAE | Equal-angle mean coverage | Gates passed |
|---|---:|---:|---:|
| Raw Full IMAGE | 14.94° | 87.2% | 1/10 |
| Prior motion + correction | 8.60° | 90.9% | 1/10 |
| Primary (locked four-train) | 5.99° | 99.7% | 3/10 |
| Secondary (locked eight-train) | 5.61° | 99.7% | 3/10 |

## Per-angle results

Each gate requires MAE ≤5°, P90 ≤10°, coverage ≥95%, and posture-band agreement ≥85% where defined. MAEs are pooled per angle over available estimates; the macro average weights the ten angles equally. Coverage uses all reference opportunities. The paired table below holds opportunities fixed.

| Angle | Raw MAE / cover | Primary MAE / P90 / cover / band / gate | Secondary MAE / P90 / cover / band / gate |
|---|---|---|---|
| leftElbow | 26.17° / 88.6% | 7.78° / 16.91° / 99.8% / 70.1% / FAIL | 6.72° / 14.42° / 99.8% / 73.9% / FAIL |
| rightElbow | 32.25° / 68.8% | 8.83° / 19.09° / 99.7% / 72.9% / FAIL | 7.75° / 17.52° / 99.7% / 79.8% / FAIL |
| leftKnee | 12.33° / 97.6% | 5.18° / 11.64° / 100.0% / 93.5% / FAIL | 5.27° / 11.82° / 100.0% / 93.7% / FAIL |
| rightKnee | 9.71° / 93.4% | 6.38° / 13.00° / 99.9% / 92.7% / FAIL | 6.24° / 12.31° / 99.9% / 92.9% / FAIL |
| leftUpper | 20.71° / 91.3% | 6.24° / 13.30° / 99.3% / 78.9% / FAIL | 6.03° / 12.97° / 99.3% / 78.6% / FAIL |
| rightUpper | 18.00° / 70.5% | 9.27° / 21.83° / 99.2% / 80.5% / FAIL | 8.39° / 18.07° / 99.2% / 79.2% / FAIL |
| leftElevation | 11.82° / 91.3% | 4.12° / 8.56° / 99.3% / n/a / PASS | 4.05° / 8.77° / 99.3% / n/a / PASS |
| rightElevation | 8.91° / 70.5% | 6.28° / 13.37° / 99.2% / n/a / FAIL | 6.21° / 14.03° / 99.2% / n/a / FAIL |
| trunkPitch | 5.68° / 99.7% | 3.29° / 6.73° / 100.0% / 94.1% / PASS | 2.99° / 5.96° / 100.0% / 94.8% / PASS |
| trunkSide | 3.82° / 99.7% | 2.50° / 5.36° / 100.0% / 93.4% / PASS | 2.47° / 5.24° / 100.0% / 92.9% / PASS |

## Primary and raw estimates on common frames

| Angle | Matched samples | Raw MAE | Primary MAE |
|---|---:|---:|---:|
| leftElbow | 9,724 | 26.17° | 7.46° |
| rightElbow | 7,551 | 32.25° | 7.77° |
| leftKnee | 10,705 | 12.33° | 5.06° |
| rightKnee | 10,243 | 9.71° | 5.92° |
| leftUpper | 10,021 | 20.71° | 5.89° |
| rightUpper | 7,736 | 18.00° | 7.05° |
| leftElevation | 10,021 | 11.82° | 3.99° |
| rightElevation | 7,736 | 8.91° | 5.11° |
| trunkPitch | 10,942 | 5.68° | 3.27° |
| trunkSide | 10,942 | 3.82° | 2.50° |

## Motion fidelity on each method’s available samples

| Angle | Raw / primary velocity MAE (°/s) | Raw / primary matched peak MAE |
|---|---|---|
| leftElbow | 32.75 / 24.73 | 32.61° / 7.54° |
| rightElbow | 28.23 / 28.41 | 31.23° / 8.27° |
| leftKnee | 37.52 / 24.50 | 10.10° / 8.96° |
| rightKnee | 36.02 / 23.88 | 12.23° / 11.59° |
| leftUpper | 31.10 / 22.32 | 21.52° / 8.37° |
| rightUpper | 29.29 / 25.46 | 19.82° / 11.84° |
| leftElevation | 26.98 / 13.75 | 18.92° / 3.54° |
| rightElevation | 25.10 / 18.37 | 17.14° / 7.50° |
| trunkPitch | 16.28 / 11.44 | 8.26° / 7.69° |
| trunkSide | 13.42 / 6.58 | 6.79° / 3.12° |

## Subject-level variation

Each participant contributes multiple correlated frames and two views per task.

| Participant | Raw macro MAE | Primary macro MAE | Secondary macro MAE | Primary gates | Secondary gates |
|---|---:|---:|---:|---:|---:|
| 3361 | 13.46° | 5.85° | 5.08° | 4/10 | 5/10 |
| 4162 | 15.71° | 5.50° | 5.40° | 3/10 | 3/10 |
| 4216 | 15.17° | 6.20° | 6.22° | 3/10 | 3/10 |
| 4279 | 15.01° | 6.51° | 5.74° | 3/10 | 3/10 |


## Historical development notes

Single-camera, browser inference only. Production release, scoring, UI and existing standalone build are unchanged. This supersedes the uploaded scaffold.
- Uses MediaPipe EfficientDet-Lite0 only for person detection, ONNX Runtime Web WASM for RTMW3D-X pose. No external request is allowed during browser evaluation.
- SimCC X/Y are **pixels**, Z is relative metric depth. Upstream codec maps Z to ±2.1744869 m; X and Z have equal tensor widths. The pinned export order is X/Y/Z, with named output axes preferred.
- Two **unvalidated** reconstruction hypotheses: pinhole with assumed focal/root distance; crop-height scaling with nominal 2 m extent. Both are hypotheses, not camera calibration. No fitted correction coefficients.
- Min(X,Y) score is a proxy, not calibrated visibility. Missing landmarks are NaN and zero confidence. Multiple-person detections are rejected.
- The first workflow runs the two development participants (1012/1118), not a final holdout. Existing sparse frames cannot validate temporal filtering. No filter/constraint ablation or production VideoUpload selector is enabled before raw geometry is evaluated.
- Evaluation reports MAE, P90, coverage, bias and posture-band agreement by task/view/subject; thresholds 5°, 10°, 95% unchanged. A successful CI process is not an accuracy pass.
- Model weights/runtime fetched on CI build host; all evaluation assets are local. No claim of a finished offline HTML package. No final accuracy, full score agreement or physical workstation validation claimed.
- References: https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/pose_estimation/rtmpose3d.py and https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose3d (Apache-2.0).

## Coverage experiment
The first run (49789903035) produced 57/144 usable RTMW3D frames. A second crop candidate uses the already-computed MediaPipe Full 2D body keypoints, not its depth or reference labels, to construct a person crop for RTMW3D. This is a single-camera hybrid candidate, not a claim of accurate identity tracking. Its latency includes Full detection. Strict EfficientDet remains as an unchanged comparator. Report zero vs multiple detections by task and camera and log paired errors. Both candidates are development only; no production enablement.

## Refinement experiment (offline development)
Adds a robust per-trial, per-camera model-derived skeletal prior (four valid observations minimum, no fixed body-size defaults). It uses MediaPipe Full predictions, never motion-capture labels. Root distance is searched against those lengths using a fixed assumed focal ratio. A confidence-anchored soft distance solver is separately evaluated on raw Full, raw RTMW3D and the camera-prior candidate; it preserves missing data and bounds displacement. Angle-level equal-weight and RTMW3D-preferred fusion with Full fallback are separate candidates; no learned confidence weighting. The prior uses all sampled frames in a trial and is therefore an offline batch hypothesis, not a causal live result. One-Euro filter implementation is tested on synthetic consecutive timestamps, not scored on sparse COMFI images; continuous-video evaluation remains required. No production scoring or thresholds modified. All candidates remain experimental.

## Supervised residual learning (development cohort only)
The 75d63a1 run passed all eight tests and browser inference. Pose-guided detection recovered 143/144 frames, with 95.1–99.3% per-angle availability for the pinhole candidate. Strict EfficientDet missed 87 frames. Soft skeletal fitting changed errors modestly and worsened elbow errors; it remains an ablation. The next run expands to the four previously examined participants 1012, 1118, 1508, 1602 (288 reference opportunities, 3 tasks, 2 cameras). All four are explicitly development subjects; 1508 and 1602 were used in an earlier holdout and are no longer untouched. Two fixed Huber-ridge residual models (affine and multi-model disagreement/missingness features) are evaluated separately by leave-one-subject, leave-one-task and leave-one-camera-out folds; no training row belongs to the excluded group. No task/camera ID or reference value enters the predictor. Final models are experimental exports only, with Python/TypeScript prediction parity and no production caller. No final candidate selection, certified uncertainty or release claim; further untouched participants are required.\n
## Frozen independent validation
Preselected multimodel residual candidate from successful development run 49823135639. Download its exact fitted coefficients, compare RTM asset hashes, and evaluate four eligible participants excluding all four development participants, selected by deterministic archive order before any predictions. No fitting or selection on the new cohort. Report per-angle MAE, P90, availability, bias, band agreement, paired baseline errors and subject/task/camera strata. All overall and stratum gates are reported separately; no production activation. Development workflow is manual during frozen evaluation. Sampled-frame offline scope only.

## Continuous-video reconstruction
Full synchronized COMFI trials decoded sequentially at 40 Hz, inference every fourth source frame (10 Hz); no isolated-pose sampling. Full IMAGE baseline, Full VIDEO tracking, causal One-Euro filtering, robust local linear trajectory smoothing, and RTMW3D/Heavy/learned 3D anchors at 1 Hz. Motion reconstruction interpolates anchor-to-tracker residuals while preserving intervening tracked movement; no extrapolated correction across missing anchors or capture gaps. Frozen learned coefficients from run 49823135639. Source reference labels are held outside the inference manifest. All eight previously examined subjects are development/evaluation only; no new holdout consumed. Per-frame error, coverage, P90, posture bands, velocity error and peak error reported separately; anchor-only comparisons use identical anchor opportunities. Production app unchanged. Runtime is not yet optimized for live use.

## Continuous-video and sequence context results (2026-12-16)
Run [49871613388](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49871613388): six of eight subject jobs succeeded; 18 unit tests and TypeScript checks passed in all jobs. 1012 and 1508 failed during Zenodo mocap archive retrieval (HTTP 403) and were retried, not omitted from the intended cohort. Four previously examined, training-excluded participants (1847, 2112, 2198, 2307) provided 11,268 aligned sampled frames across 24 single-camera trials. Two available development participants (1118, 1602) provided 5,302 samples. These are development-stage comparisons, not independent validation.

Run [49890640556](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49890640556), commit eafbed622a98ff0c6eecedd683870f3820199c5b: completed successfully. Fixed offline residual regressor takes trajectory context at +/- 0.1, 0.3, 0.5 s, model disagreement, neighboring sparse anchors, and cross-joint angular motion, with temporal support bounded to both sides of a missing frame. Training excluded all evaluation participants; only two development participants were available in this run. Comparable pooled per-angle results (MAE / coverage / P90, degrees):

| Angle | Full IMAGE | Prior motion + correction | Sequence residual | Gate |
|---|---|---|---|---|
| Left elbow | 24.25 / 89.2% / 44.46 | 11.13 / 95.8% / 22.63 | 10.45 / 98.3% / 21.18 | Fail |
| Right elbow | 24.97 / 72.4% / 43.08 | 12.51 / 78.6% / 25.82 | 9.04 / 86.6% / 19.05 | Fail |
| Left knee | 13.57 / 97.1% / 25.93 | 8.53 / 100% / 18.00 | 5.82 / 100% / 13.44 | Fail |
| Right knee | 9.18 / 95.5% / 20.82 | 7.91 / 97.7% / 16.52 | 6.51 / 99.0% / 13.42 | Fail |
| Left upper | 19.54 / 90.6% / 32.67 | 10.43 / 96.7% / 21.83 | 7.34 / 98.6% / 14.62 | Fail |
| Right upper | 15.82 / 74.0% / 25.97 | 10.97 / 79.6% / 23.52 | 7.95 / 87.6% / 19.54 | Fail |
| Left elevation | 9.51 / 90.6% / 21.18 | 6.83 / 96.7% / 15.04 | 4.89 / 98.6% / 10.43 | Fail |
| Right elevation | 8.37 / 74.0% / 17.73 | 7.38 / 79.6% / 16.32 | 5.96 / 87.6% / 13.38 | Fail |
| Trunk pitch | 6.32 / 99.3% / 14.59 | 6.77 / 100% / 13.27 | 4.26 / 100% / 8.44 | Pass |
| Trunk side | 4.15 / 99.3% / 8.79 | 3.52 / 100% / 7.19 | 2.64 / 100% / 5.35 | Pass |

Equal-angle average of pooled MAEs: 13.57 -> 8.60 -> 6.49 degrees (52.2% reduction relative to baseline, 24.6% from prior motion candidate). Availability sets differ; paired errors and motion metrics are in the uploaded sequence-report.json. Two of ten gates pass (MAE <=5, P90 <=10, coverage >=95%, band agreement >=85% where defined). Do not promote this experimental offline Python model to production. Rerun with all four development subjects if retrieval succeeds, then freeze and evaluate fresh participants. No production changes.

## Full development sequence retrain and frozen follow-up
All eight original temporal jobs now completed after retry (run 49871613388). Full development cohort training: 11,614 frames from four subjects, with the same 11,268 previously examined evaluation frames. Successful rerun of 49890640556 returned 6.346° equal-angle mean of pooled per-angle MAEs, compared with 6.486° using two training subjects. Left/right elbow 9.71°/9.73° (98.3%/86.6% coverage), left/right knee 5.11°/6.10°, upper arm 6.83°/8.70°, elevation 4.91°/6.17°, trunk pitch 3.77°, trunk side 2.43°. Two of ten complete gates pass; the older evaluation cohort is not untouched.

The frozen-sequence workflow selects per-angle model variants using only four leave-one-development-subject-out folds and a fixed precision/coverage objective (MAE + 0.15 P90 + 20 * missing fraction). Wider candidate supports require two observed temporal brackets within 1 second on each side; no extrapolation. Expanded context uses extra existing 2D/3D measurement hypotheses and temporal offsets; direction and capability remain experimental. The frozen artifact includes model and code hashes, feature-source hash, training hashes and selection details. A new cohort is deterministically selected before inference from archive order, excluding all eight prior subjects, using four independent single-camera score jobs linked to the same frozen model. Reference labels are blocked from inference, and aggregate scoring requires all four ranks. Previously examined evaluation results are diagnostic, not used to select the frozen model. Fresh results are not yet available.

## Bidirectional and adaptive anchor ablation (development only)
Separate experiment evaluates Full and Heavy tracking independently in forward and reverse temporal order, confidence-weighted robust directional consensus, and 2 Hz RTMW3D/Heavy anchors with additional missingness/disagreement-triggered attempts. Retain 1 Hz anchor positions and compare forward-only dense, directional 1 Hz and directional dense reconstruction, plus raw model passes. The same 10 Hz frames, joint definitions, and reference denominators are retained. No cross-camera fusion, no reference-dependent crop or anchor timing, no synthetic estimate for a fully invisible joint. The 1 Hz comparator inside this experiment uses fallback tracker crops when original image crops are unavailable; it is not necessarily bit-identical to the earlier run. No new cohort is consumed and no production code is activated.

### Frozen model selected; diagnostic results verified
Run [49915797569](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49915797569), freeze job successful. SHA-256 of locked model: `003968b5aa1d189875acdff274a7de1ff76ec9b8687e41aec2c1d8a509e67a76`. Artifact `frozen-sequence-model` contains the dev-fold selection reports and exact model. The sequence-layer folds operate on already-generated upstream anchor estimates fitted using the full development cohort; they are model-selection folds, not an independent end-to-end cross-validation. All new fresh evaluation participants are excluded from both upstream and sequence training.

On the same four previously examined evaluation subjects (11,268 sampled frames), the locked expanded model's equal-angle mean MAE is **6.431°** versus original four-train sequence 6.346°, prior motion reconstruction 8.598°, and baseline Full IMAGE 13.567°. Equal-angle mean coverage is **99.60%** versus 95.64%, 92.47%, and 88.19%, respectively. Three of ten full gates pass (left elevation, trunk pitch, trunk side), versus two in the previous sequence fit. Absolute error is slightly higher than the narrower-coverage four-train sequence, so do not claim improved MAE versus that model; expanded estimates include harder frames. On exactly matched opportunities vs the prior motion reconstruction, all ten MAEs improve, including right elbow 12.51° -> 9.50° over 8,856 reference opportunities. Coverage for right elbow increased from 86.6% to 99.1% vs the original four-train sequence. Frozen expanded right elbow all-frame MAE is 10.10°, P90 20.10°. Left knee 4.85° MAE, P90 10.74° remains a fail. No production change. Four untouched-subject jobs have launched; their aggregate is not available yet.

## Recovery and remaining error analysis (2026-12-16)
The primary four-subject frozen model remains unchanged. The original fresh run 49915797569 ranks 0, 2, 3 and directional run 49916401976 subjects 1012 and 1118 failed at the Zenodo mocap download (HTTP 403 on all three retries), before inference. Recovery run [49921482917](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49921482917) extracts ZIP members from the officially published v5 COMFI release (18163808), with v4 fallback, only if the server honors byte ranges. The seven archive MD5 values published on the v4/v5 records match exactly; the full archives are not locally hashed because only members are downloaded, and member CRCs are checked by ZIP extraction. No task, subject selection rule, angle formula, trained model or evaluation threshold changes. Recovery reuses the exact frozen model artifact and combines recovered ranks with the original successful job(s); all expected participants are still required for aggregate reporting. Source records: https://zenodo.org/records/17223909 and https://zenodo.org/records/18163808.

The frozen diagnostic artifact confirms bilateral elbow overestimation: left bias +5.91°, right +6.20°, with posture-band agreement 71.8% and 75.7%. Bias varies across the four original development subjects; the positive bias on the older evaluation participants is not evidence for a universal fixed offset. Right sagittal upper-arm error is particularly high in Crouching (11.03–12.41° MAE) and SideOverhead (10.82–12.13°), compared with Lifting (6.29–6.93°). These are observations from the already-examined cohort, not proof of a specific cause. The next development-only ablation compares fixed tree ensembles and a weighted projection onto geometrically feasible sagittal/elevation pairs without adding new measurements. Its first two superseded workflow versions contained an incomplete projection and a boundary-test error, respectively; use only the corrected commit edc13adbc720df3439516b872ca5dd530a852948 or later results. No fresh data used by this ablation.

A second, prespecified comparison expands sequence training from 11,614 to all 22,882 previously examined frames (eight subjects), retaining the original model architecture and feature choices. The primary frozen model remains the four-subject model; the eight-subject model is a secondary comparison, specified before fresh results were available. It is not selected from fresh outcomes. Its diagnostic folds omit each of the four previously examined evaluation participants in turn; those participants were also excluded from the upstream anchor fit. The frozen model and hashes must be established before evaluating the secondary against the identical fresh cohort. No production integration or accuracy claim yet.

### Angle-range diagnostic from original temporal artifacts
Direct reanalysis of the same 11,268 diagnostic frames shows range-dependent elbow error, not a constant offset. For reference flexion 20–40°, raw Full IMAGE left/right bias was −4.1°/−6.0°, while prior motion correction bias was +15.2°/+15.9°. At 100–140°, raw Full IMAGE bias was −40.2°/−44.0°, prior motion correction −9.8°/−14.7°. Neither side has reference observations below 20° or at/above 140° on this cohort, so this benchmark cannot establish full-range elbow validity. The observed correction compresses angle range; future development must improve range response without tuning on untouched subjects. The prior motion correction also yielded physically incompatible sagittal/elevation pairs on 2,070/10,896 left-arm and 647/8,965 right-arm co-observed frames, versus zero violations in raw Full IMAGE and raw VIDEO geometry. This directly motivates the physical consistency ablation; feasibility alone does not guarantee accuracy. Local inference of the locked sklearn 1.5.2 artifact was not possible in the container's sklearn 1.8.0/Python 3.13 environment; locked-model results are from the exact pinned CI runtime, and these range diagnostics use original JSON predictions rather than a substituted local model.


## Completed development ablations and provisional untouched results (2026-12-16)

The corrected angle-consistency run [49922194496](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49922194496) completed successfully. On the previously examined 11,268-frame diagnostic cohort, the dev-fold-selected per-angle ensemble yielded 6.397° macro MAE, and weighted feasibility projection yielded 6.385°, compared with 6.431° from locked HGB. All retained approximately 99.60% coverage and three of ten gates. The improvement is small; it does not justify replacing the locked primary. An all-angle equal blend yielded 6.341° retrospectively but was not the development-fold-selected approach. No fresh subject was used.

The prespecified eight-subject model completed training in [49922666939](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49922666939). All 22,882 previously examined frames were used in its final fit, retaining the locked architecture. SHA-256: `25061788a7264386f7c20344d6e2fd0dc2e7229fd6d699e5d96f54e2a2319549`. Its previously examined leave-one-subject-out diagnostic comparison is approximately 5.85° macro MAE (derived from rounded CI per-angle metrics), vs 6.43° for the four-training-subject lock on those diagnostic subjects. Elbow MAEs 8.34°/8.53°; three gates pass. This is not independent evidence and is not a reason to select a model based on fresh results. The secondary artifact was frozen before reading the following fresh score logs.

### Three of four preselected untouched participants have completed

Successful score jobs: 153860994731 (3361), 153844929685 (4162), 153860994871 (4216). All report the identical primary model checksum and the same predetermined cohort [3361, 4162, 4216, 4279]; each completed all six independent single-camera trials. Together they comprise 8,262 aligned samples. Below are means across each participant's ten per-angle MAEs and coverages, **computed from rounded CI output and not pooled over frames**. The final four-participant aggregate is still required; participant-level gates are not aggregate gate counts.

| Subject | Frames | Raw Full IMAGE MAE / coverage | Prior motion MAE / coverage | Locked primary MAE / coverage | Primary gates |
|---|---:|---|---|---|---:|
| 3361 | 2,286 | 13.47° / 86.9% | 8.82° / 90.0% | 5.85° / 99.5% | 4/10 |
| 4162 | 3,358 | 15.71° / 86.3% | 8.45° / 91.2% | 5.50° / 99.9% | 3/10 |
| 4216 | 2,618 | 15.17° / 88.0% | 8.79° / 90.6% | 6.20° / 99.2% | 3/10 |
| Equal-participant/equal-angle mean | 8,262 | 14.78° / 87.1% | 8.68° / 90.6% | 5.85° / 99.55% | not pooled |

Provisional mean MAE reduction vs raw: 60.4%; all three unseen participants showed lower mean error. Trunk pitch, trunk side, and left arm elevation pass the complete per-subject gate on all three; left knee passes on 3361 only. This is not a four-subject aggregate or a production accuracy guarantee. No optimization, candidate selection, or threshold modification is allowed based on these fresh observations.

Rank 3 (subject 4279) was blocked by HTTP 403 from both published Zenodo records on the recovery attempt. The original recovery run remains active for separate directional experiments and GitHub refused to rerun only the failed job while it was active. Added the official Zenodo API file-content route (same archive versions, range probes and ZIP member CRC verification); this triggered an unnecessary duplicate full recovery run, which was explicitly canceled by a scoped job. The separate [final rank-only workflow 49925627475](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49925627475) retries only 4279, then scores both already-frozen models over all four ranks, reusing completed artifacts. It verifies model SHA-256 values, cohort consistency, unique frames, 24 trials, identical primary statistics across both scoring paths, and publishes both JSON and Markdown with raw-vs-primary matched error, coverage, P90, band agreement, velocity/peak error, and subject-level variability. If the missing rank cannot be retrieved, the full report intentionally cannot publish. No production change or automatic promotion.

# Expanded single-camera arm training • December 19, 2026

**More training views and movements reduced error across all three angles in both transfer comparisons. Neither comparison met all four requirements.** This is an offline experiment. Production scoring, the release decision and the external research screen are unchanged.

## What changed

We added 24 COMFI videos with 10,278 sampled frames from people already in the 16-person training set. Cameras 4 and 6 contributed crouching, lifting and side overhead work. Cameras 0 and 2 contributed front overhead work, hammering and quick lifting. Each activity has two training people and two independent video inputs per person. Participants 4665 and 4687 provided the recordings except for front overhead work, where 4612 replaced a missing 4687 recording. The total rose from 96 to 120 training videos.

The model fits excluded all recordings of participants 4801 and 4827. Earlier evaluations of these two participants informed the choice of activities, estimation rules and subsequent model selection. These are exploratory comparisons on familiar people. Each camera supplies one trajectory, with no cross-camera lookup or fusion. Views of the same movement are correlated.

## Review candidate

The [review code](../scripts/expanded_review.py) uses the original 16-person screen to choose an estimator once per recording. It keeps the previous estimator when the signature falls inside the original training range and uses the expanded estimator otherwise. It does not use participant, camera, activity or reference values in that decision. All 36 recordings remain in the benchmark. Every elbow frame is scored. The original upper-arm motion rule still withholds up to 5% per recording and counts those omissions against coverage.

| Evaluation | Angle | Previous MAE | Review MAE | Review P90 | Coverage | Agreement |
|---|---|---:|---:|---:|---:|---:|
| Original | Left elbow | 4.28° | 4.28° | 8.11° | 100% | 91.29% |
| Original | Right elbow | 4.63° | 4.63° | 9.87° | 100% | 87.53% |
| Original | Right upper arm | 4.63° | 4.63° | 9.96° | 95.09% | 91.82% |
| Additional views | Left elbow | 7.01° | 6.16° | 13.10° | 100% | 85.52% |
| Additional views | Right elbow | 9.93° | 6.89° | 14.56° | 100% | 80.51% |
| Additional views | Right upper arm | 7.89° | 5.15° | 11.56° | 95.09% | 90.40% |
| Additional activities | Left elbow | 9.39° | 8.37° | 20.57° | 100% | 72.19% |
| Additional activities | Right elbow | 8.01° | 5.86° | 13.00° | 100% | 82.35% |
| Additional activities | Right upper arm | 7.21° | 5.08° | 10.37° | 95.11% | 92.49% |

The limits remain MAE ≤5°, nearest-rank P90 ≤10°, coverage ≥95% and posture-band agreement ≥85%. The original pooled pass includes 5,454 frame records. Three of those 12 recordings passed all three measures individually. Of 12 additional views (5,454 samples), only 4801 lifting on camera 4 passed all three. None of the 12 additional activity recordings (5,196 samples) passed all three. See the [selection and score breakdown](expanded-review.json).

**Where it still fails.** For hammering, left-elbow MAE was 13.76° and posture-band agreement was only 35.7%. For crouching on cameras 4 and 6, right-elbow MAE was 10.65°. The screen used the old model for both 4827 quick-lifting videos. This hurt the additional-activity averages compared with using the expanded model everywhere. The screen cannot authorize automated scoring.

## Controlled retraining comparison

The [matched retraining](../scripts/expanded_train.py) used the same six model seeds, architectures, epoch counts, motion filters and local environment for both fits. The only change was adding the 24 training videos. The fresh baseline differs slightly from the archived weights, so the table below compares the two fresh fits directly.

| Group | Left elbow MAE | Right elbow MAE | Right upper-arm MAE | Right upper-arm P90 |
|---|---:|---:|---:|---:|
| [Original](expanded-control-scores.json) | 4.29° → 4.36° | 4.61° → 4.63° | 4.66° → 4.57° | 10.20° → 9.91° |
| [Additional views](expanded-views-scores.json) | 7.05° → 6.16° | 9.90° → 6.89° | 7.54° → 5.15° | 15.65° → 11.56° |
| [Additional activities](expanded-activities-scores.json) | 9.43° → 8.17° | 8.21° → 5.74° | 7.06° → 5.00° | 16.30° → 10.31° |

The expanded model alone missed original right-elbow P90 at 10.17°. On additional activities, its upper-arm MAE was 4.998° before rounding, but P90 failed. On upper-arm frames available to all three models, the matched-to-expanded MAE fell from 7.24° to 5.09° on additional views (5,055 frames) and from 6.96° to 4.93° on additional activities (4,809 frames). Shared frames are diagnostic only. The formal scores use all eligible reference frames.

## Replay

1. Complete the [frozen COMFI replay](FROZEN_ARM_TRANSFER.md) in a clean working directory. The optional external data are unnecessary. Retain the numbered input ZIPs and generated files.
2. Place the additional ZIPs listed in [expanded-inputs.json](expanded-inputs.json) alongside them, named by numeric artifact ID. GitHub artifact retention is limited. The manual [training video workflow](../.github/workflows/expanded-arm-inputs.yml) and [geometry workflow](../.github/workflows/expanded-arm-geometry.yml) preserve the selections. New ZIPs require separate digest verification.
3. Run `python /path/to/scripts/replay_expanded_arms.py` to check digests, rebuild training inputs, train both sets, generate predictions and score them. Run `python /path/to/scripts/summarize_expanded.py` for the [summary and prediction hashes](expanded-summary.json). Use `OPENBLAS_NUM_THREADS=1 python /path/to/scripts/expanded_review.py` to evaluate the review candidate.
4. Run `python -m unittest discover -s /path/to/scripts -p test_expanded.py` and the prior single-arm tests. The eight checks cover training membership, distinct recordings, time boundaries, coverage and input validity.

Both retraining runs were repeated from archived inputs. The prediction hashes, full scores, summary and recording-selection results matched exactly. Eight tests passed.

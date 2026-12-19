# Frozen single-camera checks • December 19, 2026

**The pooled COMFI pass did not transfer.** All three angles missed the limits in both new comparisons. None of the 24 new recordings passed all three angles individually. The experiment leaves browser and production scoring unchanged.

The [original two-person result](SINGLE_ARM_REVIEW.md) used participants 4801 and 4827 for parameter selection. The [archive inventory](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50519464748) confirmed all 18 COMFI participants had already been used. The two checks below use previously untested recordings of the same two people. They test different conditions and cannot establish accuracy on new people.

## Results

| Recordings | Samples | Angle | MAE | P90 | Coverage | Posture-band agreement |
|---|---:|---|---:|---:|---:|---:|
| [Original](frozen-control-scores.json) | 5,454 | Left elbow | 4.28° | 8.11° | 100% | 91.29% |
| Original | 5,454 | Right elbow | 4.63° | 9.87° | 100% | 87.53% |
| Original | 5,454 | Right upper arm | 4.63° | 9.96° | 95.09% | 91.82% |
| [New views](frozen-views-scores.json) | 5,454 | Left elbow | 7.01° | 15.58° | 100% | 81.08% |
| New views | 5,454 | Right elbow | 9.93° | 23.02° | 100% | 67.97% |
| New views | 5,454 | Right upper arm | 7.89° | 16.13° | 95.09% | 86.83% |
| [New activities](frozen-activities-scores.json) | 5,196 | Left elbow | 9.39° | 23.97° | 100% | 70.48% |
| New activities | 5,196 | Right elbow | 8.01° | 16.49° | 100% | 74.25% |
| New activities | 5,196 | Right upper arm | 7.21° | 16.91° | 95.11% | 90.45% |

All gates were unchanged. MAE must be ≤5°, nearest-rank P90 ≤10°, coverage ≥95% and agreement ≥85%. We sampled every fourth frame at 10 Hz and checked all video lengths against the aligned marker references. Each camera was processed alone. Simultaneous views share reference frames, so counts are correlated. Upper-arm risk filtering withheld 268 estimates for the new views and 254 for the new activities. All omitted predictions count against coverage. Results are before the separate screening check.

- **Viewpoint.** Cameras 4 and 6 recorded the same crouching, lifting and side-overhead movements as cameras 0 and 2. Side-overhead right-elbow MAE rose from 5.08° to 11.31°. Crouching right-upper-arm MAE rose from 4.20° to 16.75°.
- **Activity.** Cameras 0 and 2 recorded front overhead, hammering and quick lifting. During hammering the left elbow reached 14.72° MAE with only 36.25% agreement. The right upper arm passed for hammering alone.
- **Screening.** The [existing feature-distance screen](frozen-screen.json) flagged all 12 new views and 10 of 12 new activities. It missed both quick-lifting recordings for 4827, which each failed all three angles. It also accepted all original recordings, only three of which passed all three angles individually. Passing the screen cannot certify accuracy.

## External research check

We also ran the same frozen estimator on the previously examined REHAB24-6 exercise. The existing screen withheld all 18 recordings. Before screening, matched-subset right-elbow and upper-arm MAEs were 40.53° and 36.25° on [camera 17](frozen-research-scores.json) and 41.83° and 46.78° on [camera 18](frozen-alternate-scores.json). These are diagnostic predictions from the learned COMFI model. The prior external manual-review estimator is separate. Some frames lacked both hip or shoulder observations, causing empty-mean warnings. The unchanged estimator still returned estimates. Count-matched subsets comprise 3,488 samples each. The common-index sensitivity rows include five additional recordings per view with one extra reference frame.

Noncommercial research evaluation using [REHAB24-6](https://doi.org/10.5281/zenodo.13305826) by Andrej Černek, Jan Sedmidubsky, Petra Budikova, Miriama Jánošová and Lukáš Katzer (2024), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Derived angles and errors only. No external model fitting or commercial data rights.

## Reproduction

We kept the [single-view rule](https://github.com/matthewecyrus-cmd/ErgoBuild/blob/72b4ab4cce6a67bbc5f78f6c19c67138cb893348/scripts/single_arm_review.py) and all six networks fixed. [Extraction](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50519535513) selected the recordings before scoring. Three downloads failed with HTTP 403. The [retry](https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/50519718799) recovered all three pairs. The [manual workflow](../.github/workflows/frozen-arm-inputs.yml) retains the full selection.

Follow the original replay instructions in SINGLE_ARM_REVIEW.md. Add the numbered ZIPs from the [extra artifact manifest](frozen-artifacts.json) to the working directory. Run `python /path/to/scripts/replay_frozen_views.py --external` from there. Omit the flag for COMFI only. Artifacts have limited retention. The extra replay checks input digests, generates predictions before scoring, then checks prediction hashes and all reported metrics. The original 5,454 controls agreed to within 0.000025° with identical masks. A separate replay from the archives reproduced all five score files and the screening summary exactly. Five regression tests passed.

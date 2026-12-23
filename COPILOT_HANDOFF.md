# ErgoBuild Investigation Status

## Branch

validation/rtmw3d-accuracy

## Objective

Reduce 4827-SideOverhead rightElbow P90.

## Important

Training data is NOT in the repository.

Required training data comes from GitHub Actions artifacts.

Do not assume the repo contains all required data.

---

## Local Fast Harness

A local harness exists outside the repository.

The harness can evaluate:

- 4827-SO P90
- MAE
- 120+ bucket bias
- 0-40 bucket bias
- Cluster 2500-2540 errors

Runtime is approximately 5 minutes.

Use harness results as primary experimental feedback.

Do not require full CI for screening.

---

## Current Findings

### Closed Hypotheses

The following have already been investigated and should not be revisited unless new evidence appears:

### Fusion bottleneck
Tested:
- 3-model subsets
- 4-model subsets
- trim variants
- fusion weighting variants
- post-hoc correction approaches

Result:
All converged to approximately the same performance ceiling.

Conclusion:
Fusion is not the primary bottleneck.

### Temporal lag
Investigated using:

4827-SideOverhead frames 2500-2540

Result:
Predictions tracked the correct trajectory shape but with reduced amplitude.

Conclusion:
The model is not arriving late.
The dominant problem is amplitude compression.

### Missing temporal features alone
Experiment:

Restore full spatial feature set
(328 → 920 spatial features)

with original architecture:

192→96→1

Result:
Performance worsened slightly.

---

## Most Important Experimental Results

Baseline:
P90 = 11.08
120+ bias = -11.51

Weighted:
P90 = 10.96
120+ bias = -11.23

Symmetric Loss:
P90 = 10.47
120+ bias = -10.12

Current interpretation:

The strongest single improvement observed so far comes from removing the asymmetric overprediction penalty:

sign_weight = np.where(e > 0, 1.25, 1.0)

↓

sign_weight = 1.0

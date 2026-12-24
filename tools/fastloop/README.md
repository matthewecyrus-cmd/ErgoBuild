# Fast Loop Harness

Self-contained celbow experiment harness. No project imports — only numpy and scipy.
Runs locally in ~5 minutes per experiment (2 seeds, 12 epochs by default).

## Setup

```bash
pip install -r requirements.txt
```

## Get the data

The harness needs training and holdout data artifacts from GitHub Actions.

```bash
python fetch_artifacts.py ./harness_data
```

This downloads ~2 GB of NPZ files from the CI pipeline and reconstructs the
expected directory layout:

```
harness_data/
  arms/          96 NPZ files (train+test+second)
  tracks/        96 NPZ files
  geometry/      48 NPZ files
  independent/
    arms/        12 NPZ files (holdout: 4801, 4827)
    tracks/      12 NPZ files
  blindref/       6 JSON files (ground-truth angles)
```

Requires the `gh` CLI authenticated with repo access.

## Run an experiment

### Predefined experiments

```bash
python run_experiment.py ./harness_data baseline
python run_experiment.py ./harness_data symmetric
python run_experiment.py ./harness_data weighted
python run_experiment.py ./harness_data weighted_sym
python run_experiment.py ./harness_data mild_asym
```

### Custom experiment

```bash
python run_experiment.py ./harness_data custom --asym 1.15 --weighted --seeds 4 --epochs 24
```

### Direct usage

```bash
python fast_celbow.py ./harness_data                          # baseline
python fast_celbow.py ./harness_data --symmetric              # symmetric Huber loss
python fast_celbow.py ./harness_data --weighted               # angle-balanced sample weights
python fast_celbow.py ./harness_data --asym 1.10              # mild asymmetry
python fast_celbow.py ./harness_data --seeds 4 --epochs 24    # more seeds/epochs
```

## Output

Each run prints per-bucket breakdown and a machine-readable summary:

```
RESULT P90=10.470 120+_bias=-8.123 0-40_bias=+5.330 cluster_peak=14.200 60-80_P90=12.340 60-80_bias=+4.560
STATUS: FAIL (target: P90 <= 10.0)
```

## Target

**4827-SideOverhead rightElbow P90 ≤ 10.0**

Current best (symmetric loss, full CI 8-seed/36-epoch): P90 = 11.58.
Fast harness is directionally accurate on tails but underestimates mid-range
degradation that emerges at full training depth.

## Architecture

- **Input:** 1929-dim feature vector (geom + spatial + smoothed + temporal diffs + side indicator)
- **Network:** 384 → 192 → 1 with leaky ReLU, symmetric Huber loss
- **Ensemble:** 2 seeds × 12 epochs (fast) or 8 seeds × 36 epochs (CI)
- **Spatial features:** 920 dimensions (confidence + pooled view + view difference + temporal context)

## What this harness tests

The harness trains on the development set (train+test+second, 16 participants)
and evaluates exclusively on 4827-SideOverhead (the failing segment). It reports:

- P90 error (target ≤ 10.0°)
- Per-bucket MAE, P90, and bias (0-40, 40-60, 60-80, 80-100, 100-120, 120+)
- Failure cluster trace (frames 2500-2540)

## Key finding

The celbow model exhibits regression-to-mean: predictions compress toward the
training distribution center (~80°). At ref > 120° it underpredicts by 12-20°,
at ref < 60° it overpredicts by 7-20°. The 60-80° bucket (354 frames, most
populated in 4827-SO) is the current bottleneck with P90 = 14.88.

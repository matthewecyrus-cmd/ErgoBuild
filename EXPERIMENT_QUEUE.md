# Celbow Experiment Queue

## Synchronized baseline

Workflow run `51615992611`:

| Experiment | P90 | 120+ bias | 0-40 bias | Cluster peak |
|---|---:|---:|---:|---:|
| BASELINE | 10.406 | -11.090 | +7.020 | 24.200 |
| SYMMETRIC | 10.745 | -9.740 | +8.140 | 23.100 |

Symmetric loss: "Improves tail bias but worsens overall P90 in synchronized workflow."

## Next experiment

Manual decision required: all committed synchronized queue configurations have been tested.

## Candidate queue

| Order | Commit | Change |
|---:|---|---|
| 1 | `59971f98ecceb0a7faadae288f6bd7eec4cf3d78` | Weight decay `.01` -> `.003`; reproduced baseline, no improvement. |
| 2 | `c7c8036240297b234a4f199f38d17447b10ad30f` | Weight decay `.003` -> `0.0`; P90 10.656 baseline / 10.953 symmetric, no improvement. |
| 3 | `fe40bdaebfdf9c2b4f4266d85fe8ddae1928cbc3` | Positive-residual weight `1.0` -> `1.10`, with weight decay `0.0`; configuration represented by active branch. |

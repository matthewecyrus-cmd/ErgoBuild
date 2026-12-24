# Celbow Experiment Queue

## Synchronized baseline

Workflow run `51615992611`:

| Experiment | P90 | 120+ bias | 0-40 bias | Cluster peak |
|---|---:|---:|---:|---:|
| BASELINE | 10.406 | -11.090 | +7.020 | 24.200 |
| SYMMETRIC | 10.745 | -9.740 | +8.140 | 23.100 |

Symmetric loss: "Improves tail bias but worsens overall P90 in synchronized workflow."

## Next experiment

Priority 1: weight decay `.003`

Create the configuration represented by commit `59971f98ecceb0a7faadae288f6bd7eec4cf3d78` on the active experiment branch: weight decay `.01` -> `.003`.

## Candidate queue

| Order | Commit | Change |
|---:|---|---|
| 1 | `59971f98ecceb0a7faadae288f6bd7eec4cf3d78` | Weight decay `.01` -> `.003`; in progress. |
| 2 | `c7c8036240297b234a4f199f38d17447b10ad30f` | Weight decay `.003` -> `0.0`. |
| 3 | `fe40bdaebfdf9c2b4f4266d85fe8ddae1928cbc3` | Positive-residual weight `1.0` -> `1.10`, with weight decay `0.0`. |

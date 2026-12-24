# Fastloop Status

Updated: 2026-12-24

## Synchronized baseline

Workflow run `51615992611` completed on commit `84c4f859741a5a0c4efaa02a2614ec1383a575d5`.

| Experiment | P90 | 120+ bias | 0-40 bias | Cluster peak |
|---|---:|---:|---:|---:|
| BASELINE | 10.406 | -11.090 | +7.020 | 24.200 |
| SYMMETRIC | 10.745 | -9.740 | +8.140 | 23.100 |

Symmetric loss: "Improves tail bias but worsens overall P90 in synchronized workflow."

## Latest branch-head run

Workflow run `51625037605` reported P90 `10.656`, 120+ bias `-11.520`, 0-40 bias `+8.230`, cluster peak `23.800`; it did not beat the synchronized baseline.

## Weight-decay `.003` run

Workflow run `51625857149` reproduced the synchronized baseline:

| Experiment | P90 | 120+ bias | 0-40 bias | Cluster peak |
|---|---:|---:|---:|---:|
| BASELINE | 10.406 | -11.090 | +7.020 | 24.200 |
| SYMMETRIC | 10.745 | -9.740 | +8.140 | 23.100 |

Symmetric loss: "Improves tail bias but worsens overall P90 in synchronized workflow."

## Next prioritized experiment

Change weight decay from `.003` to `0.0`, represented by commit `c7c8036240297b234a4f199f38d17447b10ad30f`, and test against the synchronized baseline.

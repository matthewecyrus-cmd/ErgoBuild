"""Run a named experiment and output key metrics.

Usage:
    python run_experiment.py <data_dir> <experiment_name> [fast_celbow options...]

Predefined experiments:
    baseline         asym=1.25, no weighting
    symmetric        asym=1.0, no weighting
    weighted          asym=1.25, angle-balanced weighting
    weighted_sym     asym=1.0, angle-balanced weighting
    mild_asym        asym=1.10, no weighting

Custom:
    python run_experiment.py <data_dir> custom --asym 1.15 --weighted --seeds 4

Architecture override (passed through to fast_celbow.py):
    python run_experiment.py <data_dir> baseline --hidden 512 256
    python run_experiment.py <data_dir> baseline --hidden 512 256 128

Output (always printed, machine-parseable):
    RESULT P90=X.XXX 120+_BIAS=X.XXX 0-40_BIAS=X.XXX CLUSTER_PEAK=X.XXX

Example:
    python run_experiment.py ./harness_data symmetric
    python run_experiment.py ./harness_data custom --asym 1.05 --seeds 4 --epochs 24
"""
import subprocess, sys, re
from pathlib import Path


EXPERIMENTS = {
    'baseline':     [],
    'symmetric':    ['--symmetric'],
    'weighted':     ['--weighted'],
    'weighted_sym': ['--weighted', '--symmetric'],
    'mild_asym':    ['--asym', '1.10'],
}


def parse_output(text):
    """Extract key metrics from fast_celbow.py output."""
    metrics = {}

    # P90
    m = re.search(r'P90:\s+(\d+\.\d+)', text)
    if m:
        metrics['P90'] = float(m.group(1))

    # Overall bias
    m = re.search(r'Bias:\s+([+-]?\d+\.\d+)', text)
    if m:
        metrics['bias'] = float(m.group(1))

    # Bucket biases and P90s
    for line in text.split('\n'):
        line = line.strip()
        if line.startswith('120-+') or line.startswith('120+'):
            parts = line.split()
            if len(parts) >= 5:
                metrics['120+_bias'] = float(parts[4])
                metrics['120+_P90'] = float(parts[3])
        elif line.startswith('0-40'):
            parts = line.split()
            if len(parts) >= 5:
                metrics['0-40_bias'] = float(parts[4])
                metrics['0-40_P90'] = float(parts[3])
        elif line.startswith('60-80'):
            parts = line.split()
            if len(parts) >= 5:
                metrics['60-80_bias'] = float(parts[4])
                metrics['60-80_P90'] = float(parts[3])

    # Cluster peak error
    cluster_errors = []
    in_cluster = False
    for line in text.split('\n'):
        if 'Failure Cluster' in line:
            in_cluster = True
            continue
        if in_cluster and line.strip() and line.strip()[0].isdigit():
            parts = line.split()
            if len(parts) >= 4:
                cluster_errors.append(abs(float(parts[3])))
        elif in_cluster and not line.strip():
            break

    if cluster_errors:
        metrics['cluster_peak'] = max(cluster_errors)

    return metrics


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    data_dir = sys.argv[1]
    experiment = sys.argv[2]

    # Extra CLI args after the experiment name (--seeds, --epochs, --hidden, etc.)
    passthrough_args = sys.argv[3:]

    if experiment in EXPERIMENTS:
        extra_args = EXPERIMENTS[experiment] + passthrough_args
    elif experiment == 'custom':
        extra_args = passthrough_args
    else:
        print(f"Unknown experiment: {experiment}")
        print(f"Available: {', '.join(EXPERIMENTS.keys())}, custom")
        sys.exit(1)

    script = Path(__file__).parent / 'fast_celbow.py'
    cmd = [sys.executable, str(script), data_dir] + extra_args

    print(f"Running: {experiment}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'=' * 60}")

    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)

    if result.returncode != 0:
        print(f"EXPERIMENT FAILED (exit code {result.returncode})")
        sys.exit(1)

    metrics = parse_output(result.stdout)

    # Machine-readable summary line
    parts = []
    for key in ['P90', '120+_bias', '0-40_bias', 'cluster_peak', '60-80_P90', '60-80_bias']:
        if key in metrics:
            parts.append(f"{key}={metrics[key]:+.3f}" if 'bias' in key else f"{key}={metrics[key]:.3f}")
    print(f"\nRESULT {' '.join(parts)}")

    # Pass/fail
    if 'P90' in metrics:
        status = "PASS" if metrics['P90'] <= 10.0 else "FAIL"
        print(f"STATUS: {status} (target: P90 <= 10.0)")


if __name__ == '__main__':
    main()

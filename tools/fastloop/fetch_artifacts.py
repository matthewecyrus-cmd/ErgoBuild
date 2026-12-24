"""Download required GitHub Actions artifacts and reconstruct local directory layout.

Usage:
    python fetch_artifacts.py <output_dir>
    python fetch_artifacts.py --output-dir <output_dir>

Default output: ./harness_data/

Requires: gh CLI authenticated with repo access (or GH_TOKEN env var).
"""
import subprocess, sys, shutil, os, tempfile, glob
from pathlib import Path


def run(cmd, **kwargs):
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        print(f"  FAILED: {result.stderr.strip()}")
        return False
    return True


def download_artifact(name, run_id, dest, patterns=('*.npz', '*.json'),
                      repo="matthewecyrus-cmd/ErgoBuild"):
    """Download artifact to temp dir, then move matching files to dest.

    This avoids collisions from shared metadata files (model.sha256 etc.)
    when multiple artifacts are extracted into the same directory.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        ok = run(f'gh run download {run_id} --name "{name}" --dir "{tmp}" --repo {repo}')
        if not ok:
            return False

        # Move data files (npz, json) from temp to dest, preserving subdirs
        moved = 0
        tmp_path = Path(tmp)
        for pattern in patterns:
            for f in tmp_path.rglob(pattern):
                rel = f.relative_to(tmp_path)
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(target))
                moved += 1

        print(f"  Moved {moved} files to {dest}")
        return moved > 0


def main():
    # Accept positional or --output-dir
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
        output_dir = Path(sys.argv[1])
    elif '--output-dir' in sys.argv:
        output_dir = Path(sys.argv[sys.argv.index('--output-dir') + 1])
    else:
        output_dir = Path('./harness_data')

    # Check gh is available
    if shutil.which('gh') is None:
        print("ERROR: gh CLI not found. Install from https://cli.github.com/")
        sys.exit(1)

    # Check authentication (GH_TOKEN env var or gh auth login)
    if not os.environ.get('GH_TOKEN') and not os.environ.get('GITHUB_TOKEN'):
        result = subprocess.run('gh auth status', shell=True, capture_output=True, text=True)
        if result.returncode != 0:
            print("ERROR: gh not authenticated. Run: gh auth login")
            print("  Or set GH_TOKEN environment variable.")
            sys.exit(1)

    print(f"Output directory: {output_dir}")
    print()

    # ===== Development training data =====
    # Trajectories (tracks): 4 artifacts from run 50370235837
    print("=== Downloading trajectory data (tracks) ===")
    tracks_dir = output_dir / 'tracks'
    for letter in 'ABCD':
        name = f'trajectories-{letter}-1'
        print(f"Downloading {name}...")
        if not download_artifact(name, '50370235837', tracks_dir):
            print(f"  WARNING: Failed to download {name}")

    # Arms: 4 artifacts from run 50390577993
    print("\n=== Downloading arm data ===")
    arms_dir = output_dir / 'arms'
    for letter in 'ABCD':
        name = f'arm-{letter}-1'
        print(f"Downloading {name}...")
        if not download_artifact(name, '50390577993', arms_dir):
            print(f"  WARNING: Failed to download {name}")

    # Geometry targets: from run 50397873340
    print("\n=== Downloading geometry targets ===")
    if not download_artifact('geometry-targets', '50397873340', output_dir / 'geometry'):
        print("  WARNING: Failed to download geometry-targets")

    # ===== Independent holdout data =====
    print("\n=== Downloading independent holdout data ===")
    indep_dir = output_dir / 'independent'

    # 4801
    print("Downloading independent-4801...")
    if not download_artifact('independent-4801', '50398280375', indep_dir):
        print("  WARNING: Failed to download independent-4801")

    # 4827
    print("Downloading independent-4827...")
    if not download_artifact('independent-4827', '50398516335', indep_dir):
        print("  WARNING: Failed to download independent-4827")

    # Blind reference
    print("\n=== Downloading blind reference ===")
    if not download_artifact('independent-reference', '50400343854', output_dir / 'blindref'):
        print("  WARNING: Failed to download independent-reference")

    # ===== Verify =====
    print("\n=== Verification ===")
    checks = [
        ('arms', '*.npz', 96),
        ('tracks', '*.npz', 96),
        ('geometry', '*.npz', 48),
        ('independent/arms', '*.npz', 12),
        ('independent/tracks', '*.npz', 12),
        ('blindref', '*.json', 6),
    ]

    all_ok = True
    for subdir, pattern, expected in checks:
        d = output_dir / subdir
        if not d.exists():
            print(f"  MISSING: {subdir}/")
            all_ok = False
            continue
        count = len(list(d.glob(pattern)))
        status = "OK" if count >= expected else "INCOMPLETE"
        if status != "OK":
            all_ok = False
        print(f"  {subdir}: {count} files (expected {expected}) [{status}]")

    if all_ok:
        print(f"\nAll data downloaded successfully to {output_dir}")
        print(f"\nRun experiments with:")
        print(f"  python fast_celbow.py {output_dir} --symmetric")
    else:
        print(f"\nSome downloads failed. Check errors above and retry.")
        sys.exit(1)


if __name__ == '__main__':
    main()

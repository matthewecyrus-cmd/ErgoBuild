"""MotionBERT 2D→3D lifting and angle scoring for COMFI validation.

Pipeline:
  1. Load 133-keypoint NPZs from extract_full.py
  2. Map COCO-WholeBody → H36M 17 joints
  3. Run MotionBERT 3D lifting (sliding 243-frame windows)
  4. Compute joint angles from 3D positions
  5. Output results.json compatible with comfi-report.py

Usage:
    python lift_and_score.py <full133_dir> <reference_dir> [--checkpoint <path>]

Where:
    full133_dir:   directory containing 133-keypoint NPZs from extract_full.py
    reference_dir: directory containing COMFI mocap reference CSVs
    --checkpoint:  path to MotionBERT checkpoint (default: checkpoint/MB_ft_h36m)

Output:
    benchmark-work/results.json — compatible with comfi-report.py

Requires:
    torch, MotionBERT (cloned repo on PYTHONPATH or installed)
"""
import sys, os, json, math, argparse
from pathlib import Path
import numpy as np

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parent))
from coco_to_h36m import coco133_to_h36m17, normalize_h36m, ELBOW_TRIPLETS


# ============================================================
# 3D ANGLE COMPUTATION (from reconstructed 3D joints)
# ============================================================

def vec_angle_3d(a, b):
    """Angle in degrees between vectors a and b (batch)."""
    a_norm = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
    cos = np.clip((a_norm * b_norm).sum(-1), -1, 1)
    return np.degrees(np.arccos(cos))


def compute_angles_3d(poses_3d):
    """Compute joint angles from 3D H36M poses.

    Args:
        poses_3d: (N, 17, 3) array of 3D joint positions

    Returns:
        dict of angle_name → (N,) array of angles in degrees
    """
    angles = {}

    for name, (sh_idx, el_idx, wr_idx) in ELBOW_TRIPLETS.items():
        upper = poses_3d[:, el_idx] - poses_3d[:, sh_idx]  # shoulder→elbow
        forearm = poses_3d[:, wr_idx] - poses_3d[:, el_idx]  # elbow→wrist
        angles[name] = vec_angle_3d(upper, forearm)

    # Upper arm elevation (angle from downward vertical)
    # Using spine direction as "down"
    spine_down = poses_3d[:, 0] - poses_3d[:, 8]  # pelvis - thorax = down
    spine_down = spine_down / np.maximum(
        np.linalg.norm(spine_down, axis=-1, keepdims=True), 1e-8)

    for side, prefix, sh_idx, el_idx in [
        ('left', 'left', 11, 12), ('right', 'right', 14, 15)
    ]:
        upper = poses_3d[:, el_idx] - poses_3d[:, sh_idx]
        angles[f'{prefix}Elevation'] = vec_angle_3d(spine_down, upper)

    # Trunk pitch (forward lean)
    trunk_vec = poses_3d[:, 8] - poses_3d[:, 0]  # pelvis→thorax
    vertical = np.array([0, 1, 0])[None, :]  # Y-up
    # Project trunk into sagittal plane for pitch
    angles['trunkPitch'] = 90 - vec_angle_3d(trunk_vec, np.broadcast_to(vertical, trunk_vec.shape))

    return angles


# ============================================================
# 2D FALLBACK ANGLE COMPUTATION (no MotionBERT)
# ============================================================

def compute_angles_2d(kpts_h36m):
    """Compute elbow angles from 2D projections (baseline comparison).

    Args:
        kpts_h36m: (N, 17, 3) array — x, y, confidence

    Returns:
        dict of angle_name → (N,) array of angles in degrees
    """
    angles = {}
    for name, (sh_idx, el_idx, wr_idx) in ELBOW_TRIPLETS.items():
        upper = kpts_h36m[:, el_idx, :2] - kpts_h36m[:, sh_idx, :2]
        forearm = kpts_h36m[:, wr_idx, :2] - kpts_h36m[:, el_idx, :2]
        angles[name] = vec_angle_3d(
            np.column_stack([upper, np.zeros((len(upper), 1))]),
            np.column_stack([forearm, np.zeros((len(forearm), 1))])
        )
    return angles


# ============================================================
# MOTIONBERT INFERENCE
# ============================================================

def load_motionbert(checkpoint_path):
    """Load MotionBERT model for 3D pose lifting.

    Returns the model and a function to run inference.
    """
    try:
        import torch
        # Try importing from the MotionBERT repo
        from lib.model.DSTformer import DSTformer
    except ImportError:
        print("WARNING: MotionBERT not available. Install from "
              "https://github.com/walter0807/MotionBERT", file=sys.stderr)
        return None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # MotionBERT-Lite config (matches the pretrained checkpoint)
    model = DSTformer(
        dim_in=3, dim_out=3, dim_feat=256,
        dim_rep=512, depth=5, num_heads=8,
        mlp_ratio=4, norm_layer='LayerNorm',
        maxlen=243, num_joints=17
    )

    checkpoint = torch.load(checkpoint_path, map_location=device,
                            weights_only=False)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'], strict=False)
    elif 'model_pos' in checkpoint:
        model.load_state_dict(checkpoint['model_pos'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)

    model = model.to(device).eval()
    return model, device


def lift_sequence(model, device, kpts_2d, clip_len=243):
    """Run MotionBERT on a sequence of 2D keypoints.

    Args:
        model: loaded MotionBERT model
        device: torch device
        kpts_2d: (N, 17, 3) normalized 2D keypoints
        clip_len: temporal window size (max 243)

    Returns:
        (N, 17, 3) array of 3D joint positions
    """
    import torch

    N = len(kpts_2d)
    poses_3d = np.zeros((N, 17, 3), dtype=np.float32)
    counts = np.zeros(N, dtype=np.float32)

    # Sliding window with overlap
    stride = clip_len // 2
    starts = list(range(0, max(1, N - clip_len + 1), stride))
    if starts[-1] + clip_len < N:
        starts.append(N - clip_len)

    with torch.no_grad():
        for start in starts:
            end = min(start + clip_len, N)
            clip = kpts_2d[start:end]

            # Pad if shorter than clip_len
            if len(clip) < clip_len:
                pad = np.zeros((clip_len - len(clip), 17, 3), dtype=clip.dtype)
                clip = np.concatenate([clip, pad])

            inp = torch.FloatTensor(clip).unsqueeze(0).to(device)
            out = model(inp)  # (1, clip_len, 17, 3)
            pred = out[0, :end - start].cpu().numpy()

            poses_3d[start:end] += pred
            counts[start:end] += 1

    # Average overlapping predictions
    poses_3d /= np.maximum(counts[:, None, None], 1)
    return poses_3d


# ============================================================
# REFERENCE LOADING (from COMFI mocap)
# ============================================================

def load_references(ref_dir, subject, task, camera):
    """Load COMFI mocap reference angles.

    Attempts to load from pre-computed reference files matching
    the comfi-prepare.py output format.
    """
    import csv, io

    # Try pre-computed manifest first
    manifest_path = Path(ref_dir) / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        frames = [f for f in manifest['frames']
                  if f['subject'] == subject and f['task'] == task
                  and f['camera'] == camera]
        return {f['frame']: f['expected'] for f in frames}

    return {}


# ============================================================
# MAIN: BUILD results.json
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='MotionBERT COMFI validation')
    parser.add_argument('full133_dir', help='Directory with 133-keypoint NPZs')
    parser.add_argument('reference_dir', help='Directory with COMFI references')
    parser.add_argument('--checkpoint', default=None,
                        help='MotionBERT checkpoint path')
    parser.add_argument('--mode', choices=['3d', '2d'], default='3d',
                        help='3d=MotionBERT lifting, 2d=projected angles only')
    parser.add_argument('--img-width', type=int, default=1280,
                        help='Video frame width for normalization')
    parser.add_argument('--img-height', type=int, default=720,
                        help='Video frame height for normalization')
    args = parser.parse_args()

    full133_dir = Path(args.full133_dir)
    ref_dir = Path(args.reference_dir)
    out_dir = Path('benchmark-work'); out_dir.mkdir(exist_ok=True)

    # Load MotionBERT if doing 3D lifting
    model, device = None, None
    if args.mode == '3d' and args.checkpoint:
        result = load_motionbert(args.checkpoint)
        if result:
            model, device = result
            print(f'MotionBERT loaded on {device}', flush=True)
        else:
            print('Falling back to 2D angle computation', flush=True)
            args.mode = '2d'

    # Discover trial NPZs
    npz_files = sorted(full133_dir.glob('*.npz'))
    if not npz_files:
        print(f'ERROR: No NPZ files in {full133_dir}', file=sys.stderr)
        sys.exit(1)

    rows = []
    subjects = set()
    trials = []

    for npz_path in npz_files:
        stem = npz_path.stem  # e.g. "4827-SideOverhead-0"
        parts = stem.split('-')
        if len(parts) < 3:
            print(f'Skipping {stem} — unexpected name format', flush=True)
            continue

        subject = parts[0]
        task = parts[1]
        camera = int(parts[2])
        subjects.add(subject)

        print(f'\nProcessing {stem}...', flush=True)

        # Load 133-keypoint tracks
        data = np.load(npz_path, allow_pickle=False)
        kpts_133 = data['tracks']  # (N, 133, 3)
        frame_indices = data['frames']  # (N,)
        N = len(kpts_133)

        print(f'  Frames: {N}, shape: {kpts_133.shape}', flush=True)

        # Map to H36M 17 joints
        kpts_h36m = coco133_to_h36m17(kpts_133)
        print(f'  H36M mapped: {kpts_h36m.shape}', flush=True)

        # Compute angles
        if args.mode == '3d' and model is not None:
            # Normalize for MotionBERT
            kpts_norm = normalize_h36m(kpts_h36m, args.img_width, args.img_height)
            # 3D lifting
            poses_3d = lift_sequence(model, device, kpts_norm)
            angles = compute_angles_3d(poses_3d)
            method = 'motionbert-3d'
            print(f'  3D lifting complete', flush=True)
        else:
            angles = compute_angles_2d(kpts_h36m)
            method = 'rtmpose-2d'
            print(f'  2D angles computed (no 3D lifting)', flush=True)

        # Load references
        refs = load_references(ref_dir, subject, task, camera)

        # Build result rows — one per sampled frame
        trials.append(dict(subject=subject, task=task, camera=camera,
                           sourceFrames=N, method=method))

        for i, frame_idx in enumerate(frame_indices):
            frame_idx_int = int(frame_idx)
            expected = refs.get(frame_idx_int, {})

            # Build actual angles for this frame
            actual = {}
            for angle_name, angle_values in angles.items():
                val = float(angle_values[i])
                if np.isfinite(val):
                    actual[angle_name] = round(val, 3)

            # Confidence-based acceptance (use minimum body confidence)
            body_conf = kpts_133[i, :17, 2]
            min_body_conf = float(np.nanmin(body_conf)) if np.isfinite(body_conf).any() else 0
            accepted = min_body_conf > 0.1

            row = dict(
                id=f'{stem}-{frame_idx_int}',
                subject=subject,
                task=task,
                camera=camera,
                frame=frame_idx_int,
                sourceTime=frame_idx_int / 40,
                accepted=accepted,
                expected=expected,
                actual=actual,
                fit={},  # No secondary fit model
                method=method,
                bodyConfidence=round(min_body_conf, 3),
            )

            # Per-joint confidence for diagnostics
            for name, (sh_idx, el_idx, wr_idx) in ELBOW_TRIPLETS.items():
                # Map H36M indices back to COCO for confidence
                # (confidence comes from the original COCO keypoints)
                h36m_to_coco = {11: 5, 12: 7, 13: 9, 14: 6, 15: 8, 16: 10}
                coco_sh = h36m_to_coco[sh_idx]
                coco_el = h36m_to_coco[el_idx]
                coco_wr = h36m_to_coco[wr_idx]
                row[f'{name}_conf'] = round(float(np.min([
                    kpts_133[i, coco_sh, 2],
                    kpts_133[i, coco_el, 2],
                    kpts_133[i, coco_wr, 2]
                ])), 3)

            rows.append(row)

        # Summary stats
        for name in sorted(angles.keys()):
            vals = angles[name]
            matched_refs = [refs.get(int(fi), {}).get(name) for fi in frame_indices]
            errors = [abs(v - r) for v, r in zip(vals, matched_refs)
                      if r is not None and np.isfinite(v)]
            if errors:
                mae = np.mean(errors)
                p90 = np.percentile(errors, 90)
                print(f'  {name}: MAE={mae:.2f}° P90={p90:.2f}° '
                      f'({len(errors)} matched frames)', flush=True)

    # Write results.json
    output = dict(
        dataset='COMFI v4 — MotionBERT validation',
        method=args.mode,
        subjects=sorted(subjects),
        trials=trials,
        rows=rows,
    )
    out_path = out_dir / 'results.json'
    out_path.write_text(json.dumps(output, indent=2, allow_nan=False))
    print(f'\nWrote {out_path} with {len(rows)} rows', flush=True)
    print(f'Run: python scripts/comfi-report.py', flush=True)


if __name__ == '__main__':
    main()

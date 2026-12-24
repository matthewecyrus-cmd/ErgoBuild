"""Extract all 133 RTMPose keypoints for MotionBERT validation.

Identical to arm-pixels.py except:
  - Returns all 133 keypoints (not the 50-landmark upper-body subset)
  - Output tracks shape: (N, 133, 3) where channels are (x_px, y_px, confidence)
  - Defaults to SideOverhead task only (configurable via TASKS env var)

Usage:
    SUBJECTS=4827 python extract_full.py

Requires:
    - model.zip (RTMPose ONNX) in working directory
    - tracks/ directory with existing MediaPipe track NPZs (for crop anchoring)
    - Access to COMFI video archives via comfi_recovery_archive
"""
from pathlib import Path
import json, os, hashlib, zipfile
import cv2, numpy as np, onnxruntime as ort

cv2.setNumThreads(1)
root = Path('full133'); root.mkdir(exist_ok=True)

# Load RTMPose ONNX model
with zipfile.ZipFile('model.zip') as z:
    raw = z.read(next(k for k in z.namelist() if k.endswith('.onnx')))
(root / 'model.sha256').write_text(hashlib.sha256(raw).hexdigest())

opts = ort.SessionOptions(); opts.intra_op_num_threads = 2
net = ort.InferenceSession(raw, opts, providers=['CPUExecutionProvider'])
input_name = net.get_inputs()[0].name


def sample(frame, pts):
    """Run RTMPose on a single frame, return ALL 133 keypoints."""
    good = pts[(pts[:, :, 6] > .25) & np.isfinite(pts[:, :, 0]), :2]
    if len(good) < 6:
        return np.full((133, 3), np.nan)
    lo, hi = good.min(0), good.max(0)
    span = max((hi[1] - lo[1]) * 1.47, (hi[0] - lo[0]) * 1.7, 40.)
    center = (lo + hi) / 2
    center[1] -= .065 * span
    scale = 384 / span
    mat = np.array([[scale, 0, 144 - center[0] * scale],
                    [0, scale, 192 - center[1] * scale]])
    img = cv2.warpAffine(frame, mat, (288, 384)).astype('f')
    img = (img - [103.53, 116.28, 123.675]) / [57.375, 57.12, 58.395]
    res = net.run(None, {input_name: img.transpose(2, 0, 1)[None].astype('f')})
    x, y = sorted(res, key=lambda v: v.shape[-1])
    assert x.shape[1:] == (133, 576) and y.shape[1:] == (133, 768)
    p = np.stack([x[0].argmax(1) / 2, y[0].argmax(1) / 2], 1)
    p = (p - [144, 192]) / scale + center
    confidence = np.minimum(x[0].max(1), y[0].max(1))
    # Return ALL 133 keypoints — no subset slicing
    return np.column_stack([p, confidence])


# Verify output shape
assert sample(np.zeros((384, 288, 3), np.uint8),
              np.ones((2, 16, 7))).shape == (133, 3)


def extract(source, member, stem):
    """Extract 133 keypoints from a single trial video."""
    p = Path('trial.mp4'); p.write_bytes(source.read(member))
    prior = np.load('tracks/' + stem + '.npz', allow_pickle=False)
    a = prior['tracks']
    cap = cv2.VideoCapture(str(p))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert n == int(prior['count']) and abs(cap.get(cv2.CAP_PROP_FPS) - 40) < .1
    tracks = []
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            raise RuntimeError(stem)
        if i % 4 == 0:
            tracks.append(sample(img, a[i // 4]))
    cap.release(); p.unlink()
    data = np.array(tracks, 'f')
    assert len(data) == len(a)
    np.savez_compressed(root / (stem + '.npz'), tracks=data, frames=prior['frames'])
    # Report body landmark confidence (indices 5-16 = COCO body keypoints)
    body_conf = data[:, 5:17, 2]
    print(f'FULL133 {stem}  frames={len(data)}  '
          f'body_conf_median={np.nanmedian(body_conf):.3f}  '
          f'elbow_conf=[{np.nanmedian(data[:,7,2]):.3f}, {np.nanmedian(data[:,8,2]):.3f}]  '
          f'knee_conf=[{np.nanmedian(data[:,13,2]):.3f}, {np.nanmedian(data[:,14,2]):.3f}]',
          flush=True)


# Configuration
subjects = os.environ.get('SUBJECTS', '4827').split(',')
tasks = os.environ.get('TASKS', 'SideOverhead').split(',')
cameras = [int(c) for c in os.environ.get('CAMERAS', '0,2').split(',')]

needed = {(s, t, f'camera_{c}.mp4')
          for s in subjects for t in tasks for c in cameras}

print(f'Extracting 133 keypoints: subjects={subjects} tasks={tasks} cameras={cameras}',
      flush=True)
print(f'Trials to extract: {len(needed)}', flush=True)

# Import the same archive accessor used by arm-pixels.py
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
from comfi_recovery_archive import get_archive

for i in range(1, 7):
    with get_archive(f'videos{i}.zip') as archive:
        names = {tuple(m.split('/')[-3:]): m
                 for m in archive.namelist() if m.endswith('.mp4')}
        for key in sorted(needed.intersection(names)):
            s, t, name = key
            extract(archive, names[key], s + '-' + t + '-' + name[-5])
            needed.remove(key)
    if not needed:
        break
assert not needed, needed
print('DONE — all trials extracted', flush=True)

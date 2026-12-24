"""Map COCO-WholeBody 133 keypoints to H36M 17-joint format for MotionBERT.

COCO-WholeBody body keypoints (indices 0-16):
    0=nose, 1=L_eye, 2=R_eye, 3=L_ear, 4=R_ear,
    5=L_shoulder, 6=R_shoulder, 7=L_elbow, 8=R_elbow,
    9=L_wrist, 10=R_wrist, 11=L_hip, 12=R_hip,
    13=L_knee, 14=R_knee, 15=L_ankle, 16=R_ankle

H36M 17-joint format (as used by MotionBERT):
    0=pelvis, 1=R_hip, 2=R_knee, 3=R_ankle,
    4=L_hip, 5=L_knee, 6=L_ankle,
    7=spine, 8=thorax, 9=neck/nose, 10=head,
    11=L_shoulder, 12=L_elbow, 13=L_wrist,
    14=R_shoulder, 15=R_elbow, 16=R_wrist

Input:  (N, 133, 3) where channels = (x_px, y_px, confidence)
Output: (N, 17, 3)  where channels = (x_px, y_px, confidence)
"""
import numpy as np


# Direct COCO → H36M index mapping for joints that have a 1:1 correspondence
# H36M index : COCO index
_DIRECT = {
    1: 12,   # R_hip
    2: 14,   # R_knee
    3: 16,   # R_ankle
    4: 11,   # L_hip
    5: 13,   # L_knee
    6: 15,   # L_ankle
    9: 0,    # neck/nose ← COCO nose
    11: 5,   # L_shoulder
    12: 7,   # L_elbow
    13: 9,   # L_wrist
    14: 6,   # R_shoulder
    15: 8,   # R_elbow
    16: 10,  # R_wrist
}

# Synthetic joints computed as midpoints
# H36M index : (COCO index A, COCO index B)
_MIDPOINT = {
    0: (11, 12),  # pelvis = midpoint(L_hip, R_hip)
    8: (5, 6),    # thorax = midpoint(L_shoulder, R_shoulder)
    10: (3, 4),   # head = midpoint(L_ear, R_ear)
}
# spine = midpoint(pelvis, thorax) — computed after pelvis and thorax


def coco133_to_h36m17(kpts_133):
    """Convert COCO-WholeBody 133 keypoints to H36M 17 joints.

    Args:
        kpts_133: array of shape (N, 133, 3) or (133, 3)
            Channels: (x, y, confidence)

    Returns:
        array of shape (N, 17, 3) or (17, 3)
    """
    squeeze = kpts_133.ndim == 2
    if squeeze:
        kpts_133 = kpts_133[np.newaxis]

    N = len(kpts_133)
    h36m = np.zeros((N, 17, 3), dtype=kpts_133.dtype)

    # Direct mappings
    for h36m_idx, coco_idx in _DIRECT.items():
        h36m[:, h36m_idx] = kpts_133[:, coco_idx]

    # Midpoint joints — position is average, confidence is minimum
    for h36m_idx, (a, b) in _MIDPOINT.items():
        h36m[:, h36m_idx, :2] = (kpts_133[:, a, :2] + kpts_133[:, b, :2]) / 2
        h36m[:, h36m_idx, 2] = np.minimum(kpts_133[:, a, 2], kpts_133[:, b, 2])

    # Spine = midpoint(pelvis, thorax)
    h36m[:, 7, :2] = (h36m[:, 0, :2] + h36m[:, 8, :2]) / 2
    h36m[:, 7, 2] = np.minimum(h36m[:, 0, 2], h36m[:, 8, 2])

    if squeeze:
        return h36m[0]
    return h36m


def normalize_h36m(kpts_17, img_w, img_h):
    """Normalize H36M keypoints for MotionBERT input.

    MotionBERT expects 2D keypoints normalized to [-1, 1] range,
    centered on the hip (pelvis).

    Args:
        kpts_17: (N, 17, 3) — x, y in pixels, confidence
        img_w, img_h: image dimensions

    Returns:
        (N, 17, 3) — normalized x, y, confidence
    """
    out = kpts_17.copy()
    # Normalize coordinates to [0, 1] then to [-1, 1]
    out[:, :, 0] = out[:, :, 0] / img_w * 2 - 1
    out[:, :, 1] = out[:, :, 1] / img_h * 2 - 1
    return out


# H36M joint names for readability
H36M_NAMES = [
    'Pelvis', 'R_Hip', 'R_Knee', 'R_Ankle',
    'L_Hip', 'L_Knee', 'L_Ankle',
    'Spine', 'Thorax', 'Nose', 'Head',
    'L_Shoulder', 'L_Elbow', 'L_Wrist',
    'R_Shoulder', 'R_Elbow', 'R_Wrist',
]

# Indices for angle computation from 3D output
ELBOW_TRIPLETS = {
    'leftElbow': (11, 12, 13),    # L_shoulder → L_elbow → L_wrist
    'rightElbow': (14, 15, 16),   # R_shoulder → R_elbow → R_wrist
}


if __name__ == '__main__':
    # Quick sanity check
    dummy = np.random.randn(10, 133, 3).astype('f')
    out = coco133_to_h36m17(dummy)
    assert out.shape == (10, 17, 3)
    # Verify pelvis is midpoint of hips
    expected_pelvis_x = (dummy[:, 11, 0] + dummy[:, 12, 0]) / 2
    np.testing.assert_allclose(out[:, 0, 0], expected_pelvis_x)
    print('COCO→H36M mapping verified. Shape:', out.shape)

"""Validation-only DAViD surface-depth probe for ErgoBuild.

Exact checkpoint CPU-tested in run 51706401593. Model/license provenance
is recorded in that run. This does not infer metric joints, smooth missing
samples, or claim RULA accuracy. No production endpoints. Coordinates and
native frame IDs come from an existing frozen track NPZ.

Usage: python scripts/david_depth_probe.py VIDEO TRACKS MODEL OUT
       --native-frames 344,348,352
All frame IDs must exist in the cached tracks. Use a separate invocation
for each camera; no cross-camera fusion or access to reference labels.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np

MODEL_SHA256 = "c8dc49821c95f7ab56a30150e58eba989b1d67ce988d11f083dc7350c54b883b"
ARM_SLOTS = {"right": (1, 3, 5), "left": (0, 2, 4)}


def load_track_rows(path, native_frames=None, person_idx=0):
    with np.load(path, allow_pickle=False) as data:
        for key in ("tracks", "frames", "count"):
            if key not in data:
                raise ValueError(f"Missing {key}: refuse to guess video alignment")
        tracks = np.asarray(data["tracks"])
        frames = np.asarray(data["frames"])
        count = int(np.asarray(data["count"]).item())
    if (tracks.ndim != 4 or tracks.shape[2] < 6 or tracks.shape[3] < 7 or
            not 0 <= person_idx < tracks.shape[1]):
        raise ValueError(f"Unexpected tracks shape {tracks.shape}")
    if frames.ndim != 1 or len(tracks) != len(frames) or len(frames) == 0:
        raise ValueError("Missing or inconsistent native frame IDs")
    if frames.dtype.kind not in "iu" or np.any(np.diff(frames) <= 0) or frames[0] < 0 or frames[-1] >= count:
        raise ValueError("Frame IDs must be native, increasing, unique and in bounds")
    if native_frames is None:
        indices = np.arange(len(frames))
    else:
        requested = np.asarray(sorted(set(native_frames)), dtype=np.int64)
        indices = np.searchsorted(frames, requested)
        if len(requested) == 0 or np.any(indices >= len(frames)) or np.any(frames[indices] != requested):
            raise ValueError("Requested native frame absent from cached tracks")
    return tracks[:, person_idx].astype(np.float64), indices, frames, count


def clip_crop(all_tracks, height, width, min_visibility=.65):
    """Fixed clip-wide crop, with padding, using all confident body landmarks."""
    xy = all_tracks[..., :2]
    vis = all_tracks[..., 6]
    ok = (np.isfinite(xy).all(axis=-1) & np.isfinite(vis) & (vis >= min_visibility) &
          (xy[..., 0] >= 0) & (xy[..., 0] < width) &
          (xy[..., 1] >= 0) & (xy[..., 1] < height))
    pts = xy[ok]
    if len(pts) < 12:
        return 0, 0, width, height
    lo = np.min(pts, axis=0)
    hi = np.max(pts, axis=0)
    pad = max(16., .20 * max(hi-lo))
    x0 = max(0, int(np.floor(lo[0]-pad)))
    y0 = max(0, int(np.floor(lo[1]-pad)))
    x1 = min(width, int(np.ceil(hi[0]+pad+1)))
    y1 = min(height, int(np.ceil(hi[1]+pad+1)))
    if x1-x0 < 32 or y1-y0 < 32:
        return 0, 0, width, height
    return x0, y0, x1, y1


def model_input(frame_bgr, box):
    """Official DAViD convention: BGR float32 [0,1], replicated square padding."""
    import cv2
    x0,y0,x1,y1 = box
    crop = frame_bgr[y0:y1, x0:x1]
    h,w = crop.shape[:2]
    size = max(h,w)
    top,left = (size-h)//2, (size-w)//2
    square = cv2.copyMakeBorder(crop, top, size-h-top, left, size-w-left,
                                cv2.BORDER_REPLICATE)
    while square.shape[0] > 3*512 and square.shape[1] > 3*512:
        square = cv2.pyrDown(square)
    image = cv2.resize(square, (512,512), interpolation=cv2.INTER_LINEAR)
    # Do not reverse channels. Microsoft model card specifies BGR.
    tensor = np.ascontiguousarray(image.transpose(2,0,1)[None].astype(np.float32)/255.0)
    return tensor, (top,left,size,h,w)


def undo_model_padding(raw, metadata):
    import cv2
    top,left,size,h,w = metadata
    raw = np.asarray(raw)
    if raw.shape not in ((1,512,512), (1,1,512,512)) or not np.isfinite(raw).all():
        raise ValueError(f"Unexpected DAViD map shape or nonfinite output: {raw.shape}")
    d = cv2.resize(raw.reshape(512,512), (size,size), interpolation=cv2.INTER_CUBIC)
    return d[top:top+h,left:left+w]


def sample_joint(depth_crop, landmark, box, min_visibility=.65, radius=3):
    """Missing/occluded or off-image landmarks stay missing, never clip/fill."""
    x0,y0,x1,y1 = box
    x,y = landmark[:2]
    v = landmark[6]
    if not np.isfinite([x,y,v]).all() or v < min_visibility or not (x0<=x<x1 and y0<=y<y1):
        return np.nan, np.nan
    # Approximately radius=3 DAViD pixels, mapped back to crop pixels.
    r = max(1, int(np.ceil(radius*max(x1-x0,y1-y0)/512)))
    h,w = depth_crop.shape
    cx,cy = int(round(x-x0)),int(round(y-y0))
    if not (0<=cx<w and 0<=cy<h):
        return np.nan, np.nan
    patch = depth_crop[max(0,cy-r):min(h,cy+r+1), max(0,cx-r):min(w,cx+r+1)]
    if not len(patch) or not np.isfinite(patch).all():
        return np.nan,np.nan
    med = float(np.median(patch))
    return med,float(np.median(np.abs(patch-med)))


def probe(video, tracks_file, model, output, native_frames, side, person_idx):
    import cv2
    import onnxruntime as ort
    with open(model,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Not the exact CPU-tested DAViD Base checkpoint")
    tracks, indices, frames, count = load_track_rows(tracks_file, native_frames, person_idx)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Unreadable video")
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise ValueError("Video frame count differs from native NPZ count")
        width,height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        box = clip_crop(tracks,height,width)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPU-only execution required")
        samples, spreads, coords, masks = [],[],[],[]
        arm = ARM_SLOTS[side]
        for i in indices:
            native_frame = int(frames[i])
            if not cap.set(cv2.CAP_PROP_POS_FRAMES,native_frame):
                raise ValueError(f"Cannot seek native frame {native_frame}")
            ok,image = cap.read()
            if not ok or int(round(cap.get(cv2.CAP_PROP_POS_FRAMES))) != native_frame+1:
                raise ValueError(f"Failed native frame alignment at {native_frame}")
            tensor,meta = model_input(image,box)
            depth = undo_model_padding(session.run(None,{session.get_inputs()[0].name:tensor})[0],meta)
            # Raw output convention: larger values = farther; official runtime
            # negates the model output only when inverse depth is requested.
            obs = tracks[i,list(arm)]
            values,mads = zip(*(sample_joint(depth,j,box) for j in obs))
            samples.append(values);spreads.append(mads);coords.append(obs[:,:2])
            masks.append(np.isfinite(values))
            print("PROBED",native_frame,values,flush=True)
        output = Path(output)
        output.parent.mkdir(parents=True,exist_ok=True)
        depth = np.asarray(samples)
        np.savez_compressed(output, frames=frames[indices], raw_surface_depth=depth,
            depth_differences=np.diff(depth,axis=1), patch_mad=np.asarray(spreads),
            xy=np.asarray(coords), observed=np.asarray(masks),
            crop=np.asarray(box), source_count=count, side=side,
            checkpoint_sha256=MODEL_SHA256)
    finally:
        cap.release()


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = Path(d)/"tracks.npz"
        t = np.zeros((3,2,16,7))
        t[...,6] = 1
        np.savez(f,tracks=t,frames=np.array([0,4,8]),count=12)
        _,indices,frames,count = load_track_rows(f,[4,8])
        assert indices.tolist()==[1,2] and frames[indices].tolist()==[4,8] and count==12
        try:
            load_track_rows(f,[1])
        except ValueError:
            pass
        else:
            raise AssertionError("Non-native frame silently accepted")
        np.savez(f,tracks=t)
        try:
            load_track_rows(f,[0])
        except ValueError:
            pass
        else:
            raise AssertionError("Unaligned NPZ silently accepted")
    depth=np.arange(100,dtype=float).reshape(10,10)
    limb=np.array([5.,5.,0.,0.,0.,0.,1.])
    value,_=sample_joint(depth,limb,(0,0,10,10))
    assert value==55
    limb[6]=.3
    assert np.isnan(sample_joint(depth,limb,(0,0,10,10))[0])
    limb[6]=1;limb[0]=-1
    assert np.isnan(sample_joint(depth,limb,(0,0,10,10))[0])
    print("PASS native frame mapping, missing-ID refusal, visible patch, low-vis/out-of-bounds refusal")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("video",nargs="?")
    p.add_argument("tracks",nargs="?")
    p.add_argument("model",nargs="?")
    p.add_argument("output",nargs="?")
    p.add_argument("--native-frames",help="Comma-separated native frame IDs")
    p.add_argument("--side",choices=("right","left"),default="right")
    p.add_argument("--person-idx",type=int,default=0)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:
        self_test()
    else:
        if not all((a.video,a.tracks,a.model,a.output,a.native_frames)):
            p.error("video, tracks, model, output and --native-frames are required for bounded probe")
        probe(a.video,a.tracks,a.model,a.output,[int(x) for x in a.native_frames.split(",")],a.side,a.person_idx)

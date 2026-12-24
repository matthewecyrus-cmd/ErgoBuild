"""Frozen, elbow-only COMFI diagnostic: RTMPose-L (133) -> H36M -> MotionBERT.

Inputs are single camera, sampled 10 Hz from source 40 Hz, same crops/frame IDs
as cached RTMPose-L. No fitting, cross-camera fusion or reference during inference.
MotionBERT outputs relative/normalized 3D, not verified metric positions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

SUBJECT = "4827"
TASK = "SideOverhead"
CAMERAS = (0, 2)
CLUSTER = (2496, 2544)
SHA256 = "9811155371db4ca5d20f31a36a232d41012e12e1333882888a564d741861148f"
UPSTREAM_COMMIT = "705d3a95354db8bdb696b3492e47a3b5537174ff"
ANGLE_KEYS = ("leftElbow", "rightElbow")
# H36M index -> COCO indices. Midpoints are synthetic; use minimum input
# confidence, not a fabricated high score. COCO lacks HALPE head-top; eyes
# midpoint is an explicitly approximate head landmark (not used in elbow angle).
MAPPING = ((11, 12), (12,), (14,), (16,), (11,), (13,), (15,),
           (5, 6, 11, 12), (5, 6), (0,), (1, 2),
           (5,), (7,), (9,), (6,), (8,), (10,))
L = [4, 5, 6, 11, 12, 13]
R = [1, 2, 3, 14, 15, 16]

def coco_to_h36m(raw):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 3 or raw.shape[1:] != (133, 3):
        raise ValueError(f"Expected (frames, 133, 3), got {raw.shape}")
    out = np.zeros((len(raw), 17, 3), np.float32)
    for j, ids in enumerate(MAPPING):
        k = raw[:, ids, :]
        valid = np.isfinite(k).all(axis=(1, 2)) & (k[..., 2] > 0).all(axis=1)
        out[valid, j, :2] = k[valid, :, :2].mean(axis=1)
        out[valid, j, 2] = np.clip(k[valid, :, 2].min(axis=1), 0, 1)
    return out

def normalize_clip(data):
    """Same single-trial square crop normalization as official wild inference.
    Preserve small, nonzero confidence; missing observations have zero XY/conf.
    Never use labels or another camera for scale or normalization.
    """
    valid = data[..., 2] > 0
    xy = data[..., :2][valid]
    if len(xy) < 4:
        raise ValueError("Insufficient input observations")
    lo, hi = xy.min(0), xy.max(0)
    scale = float(np.max(hi - lo))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate crop")
    out = data.copy()
    out[..., :2] = np.clip(2 * (out[..., :2] - (lo + hi) / 2) / scale, -1, 1)
    out[..., :2][~valid] = 0
    return out

def flip(x):
    y = x.copy()
    y[..., 0] *= -1
    y[..., L + R, :] = y[..., R + L, :]
    return y

def windows(n, width=243, stride=121):
    if n <= 0 or not 1 <= stride <= width <= 243:
        raise ValueError("Invalid temporal window")
    if n <= width:
        return [(0, n)]
    starts = list(range(0, n - width + 1, stride))
    if starts[-1] != n - width:
        starts.append(n - width)
    return [(i, i + width) for i in starts]

def temporal_inference(data, infer):
    """Overlapping windows weighted toward window centers; no other trial/camera."""
    out = np.zeros((len(data), 17, 3), np.float64)
    counts = np.zeros(len(data), np.float64)
    for start, end in windows(len(data)):
        x = data[start:end][None]
        a = np.asarray(infer(x))[0]
        b = flip(np.asarray(infer(flip(x))))[0]
        if a.shape != (end-start, 17, 3) or b.shape != a.shape:
            raise ValueError("Unexpected model prediction shape")
        pose = (a.astype(np.float64) + b.astype(np.float64)) / 2
        if not np.isfinite(pose).all():
            raise ValueError("Nonfinite network output")
        # Remove arbitrary root translation before overlapping estimates.
        pose -= pose[:, :1, :]
        t = np.arange(end-start, dtype=float)
        weight = 1 + np.minimum(t, t[::-1])
        out[start:end] += pose * weight[:, None, None]
        counts[start:end] += weight
    if (counts == 0).any():
        raise RuntimeError("Temporal output lost frames")
    return (out / counts[:, None, None]).astype(np.float32)

def flexion(shoulder, elbow, wrist):
    """0 degrees = straight; same convention as arm-blind-reference.py."""
    a = elbow - shoulder
    b = wrist - elbow
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cosine = np.divide((a*b).sum(-1), den, out=np.full(len(den), np.nan), where=den > 1e-8)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))

def elbow_angles(pose, kind):
    triples = {"h36m": ((11,12,13),(14,15,16)), "cached": ((0,2,4),(1,3,5)),
               "coco": ((5,7,9),(6,8,10))}[kind]
    return {k: flexion(*(pose[:,j,:] for j in inds)) for k,inds in zip(ANGLE_KEYS, triples)}

def load_model(repo, checkpoint):
    import torch
    root = Path(repo).resolve()
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"Unexpected MotionBERT code revision: {revision}")
    if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != SHA256:
        raise ValueError("MotionBERT checkpoint hash mismatch")
    sys.path.insert(0, str(root))
    from lib.utils.tools import get_config
    from lib.utils.learning import load_backbone
    cfg = get_config(str(root / "configs/pose3d/MB_ft_h36m_global_lite.yaml"))
    if (cfg.num_joints, cfg.maxlen, cfg.no_conf, cfg.gt_2d) != (17, 243, False, False):
        raise ValueError("Unexpected config")
    torch.set_num_threads(2)
    model = load_backbone(cfg)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_pos"]
    state = {k.removeprefix("module."):v for k,v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    def infer(x):
        with torch.inference_mode():
            return model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))).cpu().numpy()
    return infer

def finite_angles(pred, i):
    return {k:float(a[i]) for k,a in pred.items() if np.isfinite(a[i])}

def rows_for(camera, frames, reference, pred, raw, label, elbow_indices=(7,8)):
    rows = []
    for i, frame in enumerate(frames):
        f = int(frame)
        expected = {k:float(reference["angles"][f//4][k]) for k in ANGLE_KEYS}
        if not all(np.isfinite(list(expected.values()))):
            raise ValueError("Nonfinite ground truth")
        actual = finite_angles(pred,i)
        conf = {k: float(raw[i,j,2]) if np.isfinite(raw[i,j,2]) else None
                for k,j in zip(ANGLE_KEYS, elbow_indices)}
        review = [k for k in ANGLE_KEYS if conf[k] is None or conf[k]<.65 or k not in actual]
        rows.append(dict(id=f"{SUBJECT}-{TASK}-{camera}-{f}",subject=SUBJECT,task=TASK,
                         camera=camera,frame=f,sourceTime=f/40,expected=expected,actual=actual,
                         actualRaw=actual.copy(),fit={},accepted=len(actual)==len(ANGLE_KEYS),
                         review=review,elbowInputConfidence=conf,model=label))
    return rows

def result(rows, trials, label):
    return dict(dataset="COMFI v4 (10.5281/zenodo.17223909), cached 40 Hz reference sampled every 4 frames",
                subjects=[SUBJECT],trials=trials,model=label,rows=rows)

def json_write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False))

def report_for(data, output, report_script):
    # Execute the repository's original comfi-report.py, with the input/output
    # path convention unchanged. Keep every report rather than overwrite.
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)/"benchmark-work"
        work.mkdir()
        json_write(work/"results.json",data)
        subprocess.run([sys.executable,str(report_script)], cwd=tmp,check=True)
        report=json.loads((work/"report.json").read_text())
    json_write(output,report)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--motionbert-root",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--tracks",default="arms133")
    p.add_argument("--cached",default="arms")
    p.add_argument("--reference",default="blindref/4827-SideOverhead.json")
    p.add_argument("--output",default="benchmark-work")
    args=p.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    cached=Path(args.cached)
    fresh=Path(args.tracks)
    if (cached/"model.sha256").read_text().strip() != (fresh/"model.sha256").read_text().strip():
        raise RuntimeError("Cached and fresh RTMPose model hashes differ")
    mb=load_model(args.motionbert_root,args.checkpoint)
    # Inference must not read the reference. Persist all predictions before open.
    all_predictions=[]
    for cam in CAMERAS:
        stem=f"{SUBJECT}-{TASK}-{cam}"
        with np.load(fresh/(stem+".npz"),allow_pickle=False) as a, np.load(cached/(stem+".npz"),allow_pickle=False) as b:
            frames=a["frames"]; raw=a["tracks"]; old=b["tracks"]
            if not np.array_equal(frames,b["frames"]) or not np.array_equal(frames,np.arange(0,2644,4)):
                raise RuntimeError("Frame alignment changed")
            if old.shape != (len(frames),50,3):
                raise RuntimeError("Cached baseline unexpected shape")
            inp=normalize_clip(coco_to_h36m(raw))
            pred=temporal_inference(inp,mb)
            oldpred=elbow_angles(old[...,:2],"cached")
            # Verify extraction is comparable to old arm tracks. Report differences,
            # rather than silently switch the baseline if inference differs.
            retained=raw[:,[*range(5,13),*range(91,133)],:]
            delta=np.abs(retained-old)
            valid=np.isfinite(delta)
            parity=dict(camera=cam,finitePairs=int(valid.sum()),
                        maxAbs=float(delta[valid].max()) if valid.any() else None,
                        meanAbs=float(delta[valid].mean()) if valid.any() else None,
                        equalNanPattern=bool(np.array_equal(np.isnan(retained),np.isnan(old))),
                        close=bool(np.allclose(retained,old,equal_nan=True,atol=.01,rtol=1e-5)))
            print("RTM_PARITY",json.dumps(parity),flush=True)
            np.savez_compressed(root/(stem+"-motionbert.npz"),frames=frames,pose3d=pred,pose2d=inp)
            all_predictions.append((cam,frames,raw,pred,oldpred,old,parity))
    ref=json.loads(Path(args.reference).read_text())
    if ref["count"]!=2644 or len(ref["angles"])!=661:
        raise RuntimeError("Unexpected reference alignment")
    trials=[dict(subject=SUBJECT,task=TASK,camera=cam,sourceFrames=2644,sampleStride=4,
                 sourceFPS=40,inferenceFPS=10) for cam in CAMERAS]
    mbrows=[]; baserows=[]
    for cam,frames,raw,pred,oldpred,old,parity in all_predictions:
        mbrows.extend(rows_for(cam,frames,ref,elbow_angles(pred,"h36m"),raw,"MotionBERT-Lite"))
        baserows.extend(rows_for(cam,frames,ref,oldpred,old,"RTMPose-L cached 2D",(2,3)))
    script=Path(__file__).with_name("comfi-report.py").resolve()
    reports={}
    for label,rows in [("motionbert",mbrows),("baseline",baserows)]:
        for scope in ("full","cluster"):
            rs=rows if scope=="full" else [r for r in rows if CLUSTER[0]<=r["frame"]<=CLUSTER[1]]
            if len(rs)!=(1322 if scope=="full" else 26):
                raise RuntimeError("Unexpected evaluation size")
            d=result(rs,trials,label)
            stem=f"{label}-{scope}"
            json_write(root/(stem+"-results.json"),d)
            reports[stem]=report_for(d,root/(stem+"-report.json"),script)
    # Primary artifacts use exactly the existing schema and filenames.
    json_write(root/"results.json",result(mbrows,trials,"MotionBERT-Lite"))
    json_write(root/"report.json",reports["motionbert-full"])
    summary={"scope":"4827 SideOverhead diagnostic; already examined, not independent certification",
             "protocol":"Each camera inferred separately; 10 Hz sampled inputs; no reference fitting. 3D not metric-calibrated. Coverage is numeric output coverage, not validated visibility.",
             "p90":"Nearest-rank per unmodified comfi-report.py",
             "models":{"motionbertCheckpointSha256":SHA256,"motionbertCommit":UPSTREAM_COMMIT,
                       "rtmposeSha256":(fresh/"model.sha256").read_text().strip()},
             "parity":[x[-1] for x in all_predictions],"comparison":{}}
    for scope in ("full","cluster"):
        summary["comparison"][scope]={}
        for cam in CAMERAS:
            b=reports[f"baseline-{scope}"]["byCamera"][str(cam)]["rightElbow"]
            m=reports[f"motionbert-{scope}"]["byCamera"][str(cam)]["rightElbow"]
            summary["comparison"][scope][str(cam)]={"baseline":b,"motionbert":m,
                "meetsRequestedAngleGates":bool(m["coverage"]>=.95 and m["mae"] is not None and m["p90"] is not None and m["mae"]<=5 and m["p90"]<=10)}
    json_write(root/"comparison.json",summary)
    print("MOTIONBERT_COMPARISON",json.dumps(summary),flush=True)

if __name__=="__main__":
    main()

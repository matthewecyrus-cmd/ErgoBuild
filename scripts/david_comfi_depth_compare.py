"""Bounded independent monocular DAViD-versus-COMFI depth diagnostic.

1012 / Crouching and SideOverhead / cameras 0 and 2. Ten prespecified
midpoints of equal-duration bins per recording, using existing 10-Hz tracks
and exact *native* 40-Hz frame IDs. No reference reads until all predictions
are frozen. No cross-camera fusion, refitting to reference, or angle claims.
Surface depth is not anatomical joint-center depth, so this is a diagnostic
of whether DAViD supplies useful relative-depth information at landmarks.
"""
from pathlib import Path
import csv
import io
import json
import math
import tempfile
import numpy as np
from david_depth_probe import probe, load_track_rows
from comfi_recovery_archive import get_archive, CHECKSUMS

SUBJECT = "1012"
TASKS = ("Crouching", "SideOverhead")
CAMERAS = (0, 2)
SAMPLES = 10
VIS = .65
STRONG_DZ_M = .01
JOINTS = ("Shoulder", "Elbow", "Wrist")
DIR = Path("david-comfi-evidence")
TRACKS = Path("tracks")
MODEL = Path("david-base.onnx")


def stem(task, cam):
    return f"{SUBJECT}-{task}-{cam}"


def choose_frames(track):
    _, _, frames, _ = load_track_rows(track)
    # No reference or visibility used in selection.
    return frames[np.floor((np.arange(SAMPLES)+.5)*len(frames)/SAMPLES).astype(int)].tolist()


def predict():
    DIR.mkdir(exist_ok=True)
    with get_archive("videos1.zip") as archive:
        members = {tuple(p.split("/")[-3:]):p for p in archive.namelist() if p.endswith(".mp4")}
        for task in TASKS:
            for cam in CAMERAS:
                name=stem(task,cam)
                track=TRACKS/f"{name}.npz"
                native=choose_frames(track)
                member=members[(SUBJECT,task,f"camera_{cam}.mp4")]
                print("SELECTED",name,native,member,flush=True)
                with tempfile.TemporaryDirectory() as tmp:
                    video=Path(tmp)/"clip.mp4"
                    video.write_bytes(archive.read(member))
                    print("EXTRACTED_MEMBER",video.stat().st_size,flush=True)
                    probe(video,track,MODEL,DIR/f"{name}.npz",native,"right",0)


def calibrations():
    import cv2
    CHECKSUMS["cam_params.zip"]="ad4af29016b28e3cb7a52687cf4ce12e"
    ans = {}
    with get_archive("cam_params.zip") as z:
        for cam in CAMERAS:
            prefix=f"cam_params/{SUBJECT}"
            raw=z.read(f"{prefix}/extrinsics/cam_to_world/camera_{cam}/soder.txt").decode()
            ls=raw.splitlines()
            ri=ls.index("Rotation Matrix (R):")+1
            di=ls.index("Translation Vector (d):")+1
            R=np.loadtxt(ls[ri:ri+3]); d=np.loadtxt([ls[di]]).reshape(3)
            if abs(np.linalg.det(R)-1)>.01:
                raise ValueError("Invalid camera rotation")
            with tempfile.NamedTemporaryFile(suffix=".yaml") as f:
                f.write(z.read(f"{prefix}/intrinsics/camera_{cam}_intrinsics.yaml")); f.flush()
                fs=cv2.FileStorage(f.name,cv2.FILE_STORAGE_READ)
                K=fs.getNode("K").mat(); D=fs.getNode("D").mat(); fs.release()
            if K is None or D is None:
                raise ValueError("Invalid camera intrinsics")
            ans[cam]=(K,D,R,d)
    return ans


def finite_float(x):
    return float(x) if np.isfinite(x) else None


def med(x):
    return float(np.median(x)) if len(x) else None


def corr(a,b):
    if len(a)<3 or np.std(a)<1e-12 or np.std(b)<1e-12:
        return None
    return float(np.corrcoef(a,b)[0,1])


def metrics(pred, ref, paired):
    # Every model is evaluated on the same finite DAViD+MediaPipe observations.
    strong = paired & (np.abs(ref)>=STRONG_DZ_M)
    signs = np.sign(pred[strong])==np.sign(ref[strong])
    # Positive scale oracle per frame measures direction/ratio only. It never
    # supplies a model prediction, is not metric depth error, and uses GT.
    joint_pair=paired.all(axis=1)
    pn=np.linalg.norm(pred,axis=1); rn=np.linalg.norm(ref,axis=1)
    direction=joint_pair & (pn>1e-9) & (rn>=STRONG_DZ_M)
    v=pred[direction]; w=ref[direction]
    dot=np.sum(v*w,axis=1)
    cos=np.clip(dot/(pn[direction]*rn[direction]),-1,1)
    scale=np.maximum(0.,dot/np.sum(v*v,axis=1))
    normalized_error=np.linalg.norm(v*scale[:,None]-w,axis=1)/rn[direction]
    return {
        "paired_segments":int(paired.sum()),
        "strong_segments":int(strong.sum()),
        "correct_strong_sign":int(signs.sum()),
        "sign_agreement":float(signs.mean()) if len(signs) else None,
        "pearson_raw":corr(pred[paired],ref[paired]),
        "vector_frames":int(direction.sum()),
        "median_vector_direction_error_deg":med(np.degrees(np.arccos(cos))),
        "median_oracle_positive_scale_relative_error":med(normalized_error),
        "upper_strong_sign":int(((np.sign(pred)==np.sign(ref))&strong)[:,0].sum()),
        "upper_strong_count":int(strong[:,0].sum()),
        "forearm_strong_sign":int(((np.sign(pred)==np.sign(ref))&strong)[:,1].sum()),
        "forearm_strong_count":int(strong[:,1].sum()),
    }


def score():
    import cv2
    cal=calibrations()
    rows=[]; records=[]; all_values=[]
    with get_archive("mocap.zip") as z:
        for task in TASKS:
            source=f"mocap/aligned/{SUBJECT}/{task}/joint_center_positions.csv"
            csvrows=list(csv.DictReader(io.StringIO(z.read(source).decode("utf-8-sig"))))
            xyz=np.array([[[float(r[f"Right_{j}_{ax}[mm]"])/1000 for ax in "XYZ"] for j in JOINTS] for r in csvrows])
            for cam in CAMERAS:
                name=stem(task,cam)
                p=np.load(DIR/f"{name}.npz",allow_pickle=False)
                track, _, native, count=load_track_rows(TRACKS/f"{name}.npz")
                ids=p["frames"]; idx=np.searchsorted(native,ids)
                if count!=len(csvrows) or count!=int(p["source_count"]) or not np.array_equal(ids,native[idx]):
                    raise ValueError("Unaligned source length or frame IDs")
                K,D,R,d=cal[cam]
                # Same camera-to-world convention as previously verified projection audit.
                cam_xyz=(xyz[ids]-d)@R
                if not np.isfinite(cam_xyz).all() or (cam_xyz[...,2]<=0).any():
                    raise ValueError("Invalid camera-space reference")
                pix=cv2.projectPoints(cam_xyz.reshape(-1,3),np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,3,2)
                obs=track[idx][:,[1,3,5],:]
                if not np.allclose(obs[:,:,:2],p["xy"],equal_nan=True):
                    raise ValueError("Sample coordinates differ from frozen track")
                ref=np.diff(cam_xyz[...,2],axis=1)
                david=p["depth_differences"]
                image=np.diff(obs[:,:,2],axis=1)
                world=np.diff(obs[:,:,5],axis=1)
                valid_joint=np.isfinite(obs[:,:,6])&(obs[:,:,6]>=VIS)&p["observed"]
                valid=valid_joint[:,:-1]&valid_joint[:,1:]&np.isfinite(david)&np.isfinite(image)&np.isfinite(world)
                pixelerr=np.linalg.norm(obs[:,:,:2]-pix,axis=2)
                for n,f in enumerate(ids):
                    rows.append({
                        "recording":name,"frame":int(f),"source_time_s":float(f/40.),
                        "reference_camera_z_m":[finite_float(x) for x in cam_xyz[n,:,2]],
                        "david_surface_depth":[finite_float(x) for x in p["raw_surface_depth"][n]],
                        "reference_dz_m":[finite_float(x) for x in ref[n]],
                        "david_dz_relative":[finite_float(x) for x in david[n]],
                        "mediapipe_image_dz_px":[finite_float(x) for x in image[n]],
                        "mediapipe_world_dz_m":[finite_float(x) for x in world[n]],
                        "visibility":[finite_float(x) for x in obs[n,:,6]],
                        "patch_mad":[finite_float(x) for x in p["patch_mad"][n]],
                        "landmark_reprojection_error_px":[finite_float(x) for x in pixelerr[n]],
                        "paired_segments":[bool(x) for x in valid[n]],
                    })
                models={m:metrics(v,ref,valid) for m,v in (("david",david),("mediapipe_world",world),("mediapipe_image",image))}
                rec={"recording":name,"sampled_frames":len(ids),"paired_segments":int(valid.sum()),
                     "possible_segments":len(ids)*2,"median_visible_pixel_error":med(pixelerr[valid_joint&np.isfinite(pixelerr)]),"models":models}
                records.append(rec)
                all_values.append((david,world,image,ref,valid))
                print("DEPTH_COMPARISON",json.dumps(rec,allow_nan=False),flush=True)
    Dv,W,I,Ref,V=(np.concatenate([v[k] for v in all_values],axis=0) for k in range(5))
    pooled={m:metrics(v,Ref,V) for m,v in (("david",Dv),("mediapipe_world",W),("mediapipe_image",I))}
    result={
        "scope":"Offline exploratory depth-only diagnostic, no deployment or RULA accuracy claim",
        "recordings":records,
        "pooled_models":pooled,
        "sampled_frames":len(Ref),
        "paired_segments":int(V.sum()),
        "possible_segments":int(V.size),
        "strong_depth_threshold_m":STRONG_DZ_M,
        "visibility_threshold":VIS,
        "limitations":["One previously examined subject; 10 uniformly distributed frames per clip; not holdout validation",
                       "DAViD predicts surface rather than joint-center depth, and per-frame relative scale is not metric",
                       "Magnitude direction/ratio diagnostic uses a positive oracle scale only, not an implementable angle estimator",
                       "Pooled raw correlation is descriptive only due to differing per-frame depth scales",
                       "No human review, no other camera used for any prediction",
                       "No production change; pretrained backbone initialization provenance remains undocumented"],
        "rows":rows,
    }
    (DIR/"depth-comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("POOLED",json.dumps(pooled,allow_nan=False),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["predict","score"])
    a=p.parse_args()
    if a.phase=="predict":
        predict()
    else:
        score()

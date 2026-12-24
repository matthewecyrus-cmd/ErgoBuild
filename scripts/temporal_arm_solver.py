"""First blind CPU-only single-view fixed-length arm experiment.

No COMFI labels, reference camera calibration, other camera, task-specific fit or
trainable parameters are read by the solver. The input is a native-rate cached
MediaPipe Heavy observation stream. This is an arm-only prototype, not a full
body backend. It assumes a weak-perspective camera.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

ARM = (12, 14, 16)
TORSO = ((11, 12), (11, 23), (12, 24), (23, 24))
SIGNS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
MAX_FLEXION = 150.0
MODEL = "temporal-arm-fixed-length-v0"

def angle(a, b):
    cosine = (a*b).sum(axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))

def smooth(x, confidence, sigma):
    weights = np.broadcast_to(confidence[...,None], x.shape).copy()
    weights[~np.isfinite(x)] = 0
    num = gaussian_filter1d(np.nan_to_num(x)*weights, sigma, axis=0, mode="nearest")
    den = gaussian_filter1d(weights, sigma, axis=0, mode="nearest")
    return np.divide(num, den, out=np.full_like(num,np.nan), where=den>1e-8)

def solve(image, world, confidence, fps, width, height):
    # Confidence-weighted image smoothing, no reference and no hard binary gate.
    # Image normalized coordinates must be converted to common pixel units.
    p = image[..., :2].astype(float)*[width, height]
    w = world.astype(float)
    c = np.clip(np.nan_to_num(confidence.min(axis=-1)), 0, 1)
    p = smooth(p, c, max(fps*.075, .5))
    arm = np.array(ARM)
    wseg = np.diff(w[:,arm], axis=1)
    obs = np.diff(p[:,arm], axis=1)
    segconf = np.minimum(c[:,arm[:-1]], c[:,arm[1:]])
    # Estimate constant segment lengths within this recording from visible
    # Heavy predictions, independently per segment. Not measured anthropometry.
    lengths = []
    for k in range(2):
        norm = np.linalg.norm(wseg[:,k], axis=-1)
        valid = (segconf[:,k]>=.65)&np.isfinite(norm)&(norm>1e-3)
        if valid.sum()<max(5, fps//2):
            raise ValueError("Too few visible observations to estimate segment lengths")
        lengths.append(np.median(norm[valid]))
    lengths = np.array(lengths)
    # Estimate weak-perspective pixel-per-metre scale from torso only.
    # Do not use arm geometry or calibrated COMFI camera parameters.
    dp = np.stack([p[:,j]-p[:,i] for i,j in TORSO],axis=1)
    dw = np.stack([w[:,j,:2]-w[:,i,:2] for i,j in TORSO],axis=1)
    tc = np.stack([np.minimum(c[:,i],c[:,j]) for i,j in TORSO],axis=1)
    scale_obs = np.linalg.norm(dp,axis=-1) / np.maximum(np.linalg.norm(dw,axis=-1),1e-8)
    valid = (tc>=.65)&np.isfinite(scale_obs)&(np.linalg.norm(dw,axis=-1)>.05)
    scale_values = np.where(valid, scale_obs, np.nan)
    scale = np.nanmedian(scale_values,axis=1)
    scale = smooth(scale[:,None],np.isfinite(scale).astype(float),max(fps*.25,.5))[:,0]
    if not np.all(np.isfinite(scale)&(scale>0)):
        raise ValueError("Cannot estimate torso image scale")
    # Closest feasible projected segment in metric units, then both signs
    # of the unobserved depth component. Fixed length enforced exactly.
    projected = obs / scale[:,None,None]
    plen = np.linalg.norm(projected,axis=-1)
    clipped = projected * np.minimum(1,lengths[None,:]/np.maximum(plen,1e-8))[...,None]
    depth = np.sqrt(np.maximum(0,lengths[None,:]**2-(clipped**2).sum(axis=-1)))
    n = len(image)
    states = np.empty((n,4,2,3))
    states[...,:2] = clipped[:,None,:,:]
    states[...,2] = depth[:,None,:]*SIGNS[None,:,:]
    flex = angle(states[:,:,0],states[:,:,1])
    unit = states / lengths[None,None,:,None]
    prior = wseg/np.maximum(np.linalg.norm(wseg,axis=-1,keepdims=True),1e-8)
    # Weak directional prior, strongest for high-confidence MediaPipe
    # observations. 2-D reprojection is identical between sign branches.
    emission = np.sum(np.nan_to_num((unit-prior[:,None,:,:])**2)*segconf[:,None,:,None],axis=(2,3))*.25
    feasible = np.isfinite(flex)&(flex<=MAX_FLEXION+1e-8)
    emission[~feasible] = np.inf
    selected = np.full(n,-1,int)
    # Viterbi on four branches over each contiguous feasible segment.
    # Direction changes are penalized; no ground-truth data influences choices.
    t=0
    while t<n:
        if not feasible[t].any():
            t+=1; continue
        start=t
        last=emission[t].copy()
        back=[]
        t+=1
        while t<n and feasible[t].any():
            transition = 4*np.sum((unit[t-1,:,None]-unit[t,None,:])**2,axis=(2,3))
            step=last[:,None]+transition
            new=emission[t]+np.min(step,axis=0)
            if not np.isfinite(new).any():
                break
            back.append(np.argmin(step,axis=0))
            last=new
            t+=1
        state=int(np.argmin(last))
        selected[t-1]=state
        for i in range(len(back)-1,-1,-1):
            state=int(back[i][state])
            selected[start+i]=state
    pred=np.full(n,np.nan)
    joints=np.full((n,3,3),np.nan)
    ok=selected>=0
    pred[ok]=flex[np.flatnonzero(ok),selected[ok]]
    vec=states[np.flatnonzero(ok),selected[ok]]
    # Return shoulder-centred 3D joints in the estimated camera axes.
    joints[ok,0]=0
    joints[ok,1]=vec[:,0]
    joints[ok,2]=vec[:,0]+vec[:,1]
    # Reprojection error with shoulder fixed at observed location.
    projected_joints = joints[...,:2]*scale[:,None,None] + p[:,arm[:1]]
    px = np.linalg.norm(projected_joints-p[:,arm],axis=-1)
    diag={"segmentLengthsM":lengths.tolist(),"scalePxPerMMedian":float(np.median(scale)),
          "projectedSegmentClippedFraction":(plen>lengths[None,:]).mean(axis=0).tolist(),
          "validFrames":int(ok.sum()),"frames":n,
          "meanReprojectionErrorPixels":float(np.nanmean(px)),
          "ambiguousFramesWithMultipleFeasibleSigns":int((feasible.sum(axis=1)>1).sum()),
          "maxBoneLengthErrorM":float(np.nanmax(np.abs(np.linalg.norm(np.diff(joints,axis=1),axis=-1)-lengths)))}
    return pred, joints, selected, diag

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("input",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--width", required=True,type=int)
    ap.add_argument("--height", required=True,type=int)
    args=ap.parse_args()
    start=time.perf_counter()
    data=np.load(args.input,allow_pickle=False)
    fps=int(data["sourceFPS"])
    pred,joints,state,diag=solve(data["image"],data["world"],data["confidence"],fps,args.width,args.height)
    diag["runtimeSeconds"]=time.perf_counter()-start
    np.savez_compressed(args.output,frames=data["frames"],rightElbow=pred,joints=joints,depthState=state,sourceFPS=fps)
    args.output.with_suffix(".json").write_text(json.dumps(diag,indent=2,allow_nan=False)+"\n")
    print(json.dumps(diag,indent=2))
if __name__=="__main__":
    main()

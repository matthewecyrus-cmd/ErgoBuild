"""CPU image-only evidence for arm landmark hypotheses. No pose model or reference.
Extracts only numerical geometry, oriented gradients and bidirectional optical
flow descriptors; never stores video frames or cropped images.
"""
from __future__ import annotations
import argparse, json, tempfile
from pathlib import Path
import numpy as np
import cv2

cv2.setNumThreads(1)
GROUPS=("arm2d","body_direct","body_mirror")
GEOM_NAMES=("length_over_torso","direction_x","direction_y","joint_conf_min","joint_conf_mean")
PIXEL_NAMES=("edge_along","edge_across","edge_ratio","flank_contrast","patch_std",
             "flow_valid_fraction","flow_error_median","flow_error_p90","flow_forward_backward_median",
             "flow_displacement_median","flow_prediction_displacement_median")
# Twelve groups: each source, side, upper-arm and forearm. Source directions
# are anatomical shoulder -> elbow -> wrist; no camera pairing.
def groups(a,b,factor,shape):
    out=[]; geo=[]; pts=[]
    h,w=shape
    for name in GROUPS:
        if name=="arm2d": p=a[:8,:2]; c=a[:8,2]
        else:
            d=b[0 if name=="body_direct" else 1]
            p=d[:8,:2]; c=d[:8,6]
        p=p.astype(float)*factor
        torso=np.linalg.norm((p[0]+p[1]-p[6]-p[7])/2)
        for side in (0,1):
            for start,end in ((side,side+2),(side+2,side+4)):
                x,y=p[start],p[end]; u=y-x; length=np.linalg.norm(u)
                usable=np.isfinite([*x,*y,torso,length]).all() and length>=3 and torso>=10
                if not usable:
                    out.append(None);geo.append([np.nan]*len(GEOM_NAMES));pts.append(None);continue
                direction=u/length; normal=np.array([-direction[1],direction[0]])
                # Arm width is a fixed scale-relative sampling choice, not an
                # asserted anatomical width. Flow points stay inside the band.
                half=np.clip(.055*torso,3,22)
                g=np.array([x+t*u+k*half*normal for t in (.20,.35,.50,.65,.80) for k in (-.45,0,.45)],np.float32)
                if not ((g[:,0]>=1)&(g[:,0]<w-1)&(g[:,1]>=1)&(g[:,1]<h-1)).all():g=None
                cc=c[[start,end]]
                geo.append([length/torso,direction[0],direction[1],
                            float(np.min(cc)) if np.isfinite(cc).all() else np.nan,
                            float(np.mean(cc)) if np.isfinite(cc).all() else np.nan])
                out.append((x,u,normal,half,torso));pts.append(g)
    return out,np.asarray(geo,np.float32),pts

def appearance(gray,item):
    if item is None:return [np.nan]*5
    x,u,n,width,torso=item
    v=np.linspace(.12,.88,21)
    k=np.linspace(-2,2,17)
    xy=x+v[:,None,None]*u[None,None,:]+k[None,:,None]*width*n[None,None,:]
    h,w=gray.shape
    if ((xy[...,0]<1)|(xy[...,0]>=w-1)|(xy[...,1]<1)|(xy[...,1]>=h-1)).any():return [np.nan]*5
    patch=cv2.remap(gray,xy[...,0].astype('f'),xy[...,1].astype('f'),cv2.INTER_LINEAR).astype(float)/255
    along=np.mean(np.abs(np.diff(patch,axis=0)))
    across=np.mean(np.abs(np.diff(patch,axis=1)))
    core=patch[:,6:11].mean()
    flank=(patch[:,:3].mean()+patch[:,-3:].mean())/2
    return [along,across,across/(along+across+1e-6),abs(core-flank),float(np.std(patch))]

def flow(prev,gray,old_pts,new_pts,items):
    result=np.full((len(items),6),np.nan,np.float32)
    active=[i for i,(p,q,x) in enumerate(zip(old_pts,new_pts,items)) if p is not None and q is not None and x is not None]
    if not active:return result
    p=np.vstack([old_pts[i] for i in active]).reshape(-1,1,2)
    q=np.vstack([new_pts[i] for i in active]).reshape(-1,2)
    opts=dict(winSize=(17,17),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
    f,s,_=cv2.calcOpticalFlowPyrLK(prev,gray,p,None,**opts)
    if f is None:return result
    back,t,_=cv2.calcOpticalFlowPyrLK(gray,prev,f,None,**opts)
    if back is None:return result
    f=f.reshape(-1,2);p=p.reshape(-1,2);back=back.reshape(-1,2)
    fb=np.linalg.norm(back-p,axis=1)
    valid=(s.ravel()==1)&(t.ravel()==1)&np.isfinite(f).all(1)&(fb<=1.5)
    for pos,i in enumerate(active):
        ix=slice(pos*15,(pos+1)*15);ok=valid[ix]; scale=items[i][-1]
        result[i,0]=ok.mean()
        if ok.sum()<4:continue
        err=np.linalg.norm(f[ix]-q[ix],axis=1)[ok]/scale
        result[i,1:]=[np.median(err),np.percentile(err,90),np.median(fb[ix][ok])/scale,
                       np.median(np.linalg.norm(f[ix]-p[ix],axis=1)[ok])/scale,
                       np.median(np.linalg.norm(q[ix]-p[ix],axis=1)[ok])/scale]
    return result

def gray_frame(frame):
    h,w=frame.shape[:2];factor=min(1.,640/max(h,w))
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if factor<1:gray=cv2.resize(gray,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
    return gray,factor

def extract(video,arm_path,track_path,out):
    with np.load(arm_path,allow_pickle=False) as a,np.load(track_path,allow_pickle=False) as b:
        frames=a["frames"].copy(); arm=a["tracks"].copy(); body=b["tracks"].copy();count=int(b["count"])
        if not np.array_equal(frames,b["frames"]) or not np.array_equal(frames,np.arange(0,count,4)):raise ValueError("unaligned native frame IDs")
    if arm.shape!=(len(frames),50,3) or body.shape!=(len(frames),2,16,7):raise ValueError("bad track shapes")
    cap=cv2.VideoCapture(str(video)); n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    if n!=count or abs(fps-40)>.1:raise ValueError(f"video mismatch {video}: {n=} {count=} {fps=}")
    gs=[];ps=[];prev=None;old=None
    try:
        for idx,fid in enumerate(frames):
            if idx: # skip exactly the native frames between sampled observations
                for _ in range(3):
                    if not cap.grab():raise ValueError("video truncated")
            ok,frame=cap.read()
            if not ok:raise ValueError(f"decode {fid}")
            gray,factor=gray_frame(frame)
            items,g,points=groups(arm[idx],body[idx],factor,gray.shape)
            app=np.asarray([appearance(gray,x) for x in items],np.float32)
            fl=np.full((12,6),np.nan,np.float32) if prev is None else flow(prev,gray,old,points,items)
            gs.append(g);ps.append(np.column_stack([app,fl]));prev,old=gray,points
    finally:cap.release()
    geo=np.asarray(gs,np.float32);pixel=np.asarray(ps,np.float32)
    if geo.shape!=(len(frames),12,len(GEOM_NAMES)) or pixel.shape!=(len(frames),12,len(PIXEL_NAMES)):raise AssertionError("descriptor shape")
    out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out,frames=frames,geometry=geo,pixels=pixel,geometry_names=np.array(GEOM_NAMES),pixel_names=np.array(PIXEL_NAMES),sources=np.array(GROUPS),count=count)
    print("EXTRACT",out.name,"frames",len(frames),"pixel_finite",round(float(np.isfinite(pixel).mean()),3),flush=True)

def selftest():
    # Synthetic translated image: flow must prefer correct movement over wrong
    # detector motion; independent from COMFI and not an ergonomic accuracy test.
    r=np.random.default_rng(8);old=r.integers(0,256,(180,220),dtype=np.uint8)
    new=cv2.warpAffine(old,np.float32([[1,0,4],[0,1,2]]),(220,180))
    p=np.array([[50+x*5,70+y*3] for x in range(5) for y in range(3)],np.float32)
    items=[(None,None,None,None,80)]*2
    f=flow(old,new,[p,p],[p+[4,2],p+[12,2]],items)
    assert f[0,0]>.8 and f[0,1]<.02 and f[1,1]>.06,(f)
    # Geometry and appearance must preserve unsupported inputs.
    g,geo,pts=groups(np.full((50,3),np.nan),np.full((2,16,7),np.nan),1,(180,220))
    assert np.isnan(geo).all() and all(p is None for p in pts) and np.isnan(appearance(old,g[0])).all()
    print("PIXEL SELFTEST PASS",f[:,1],flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--selftest",action="store_true");ap.add_argument("--video",type=Path);ap.add_argument("--arms",type=Path);ap.add_argument("--tracks",type=Path);ap.add_argument("--out",type=Path);a=ap.parse_args()
    if a.selftest:selftest()
    if a.video:extract(a.video,a.arms,a.tracks,a.out)
if __name__=="__main__":main()

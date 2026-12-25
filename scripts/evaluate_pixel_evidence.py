"""Fixed pixel-evidence ablation for SideOverhead elbow posture classification.

Development subjects: 3361, 4162, 4216, 4279 (historical out-of-fold arm predictions).
Evaluation: 4801, 4827 (historical independent, but previously inspected).
Each camera is processed separately. Train once on dev and test the two other
subjects. No hyperparameter search. Geometry-only and geometry+pixels use the
same regularized logistic estimator and same disagreement frames. Neither
can override unanimous candidate categories. Return an actual candidate angle
closest to seqarm among estimators in the selected category; no invented angle.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, math, time
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

DEV=("3361","4162","4216","4279")
EVAL=("4801","4827")
M=("seqarm","limb","compact","celbow","delbow")
KEY=("leftElbow","rightElbow")
DEV_SUFFIX=("fold","fold","loo","loo","loo")
def band(a):return np.where(np.isfinite(a),((a<60)|(a>100)).astype(float),np.nan)
def ref_elbows(p):
    u=p[:,2:4]-p[:,:2];v=p[:,4:6]-p[:,2:4]
    denom=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
    d=np.divide(np.sum(u*v,axis=-1),denom,out=np.full(denom.shape,np.nan),where=denom>1e-9)
    return np.degrees(np.arccos(np.clip(d,-1,1)))

def load_predictions(root,group):
    return [json.loads((root/f"{m}-{s}.json").read_text()) for m,s in zip(M,DEV_SUFFIX if group=="dev" else ["all"]*5)]
def get_pred(pred,ids):
    # A missing reference ID is an alignment error, never a silent join/drop.
    missing=[k for k in ids if any(k not in p for p in pred)]
    if missing:raise ValueError(f"missing prediction {missing[:4]}")
    rows=[]
    for k in ids:
        a=[]
        for side in KEY:
            for p in pred:
                v=np.asarray(p[k].get(side,[]),float)
                a.append(float(v.mean()) if v.size and np.isfinite(v).all() else np.nan)
        rows.append(a)
    return np.asarray(rows).reshape(-1,2,5)

def avg5(a):
    out=np.full_like(a,np.nan)
    for i in range(len(a)):
        s=a[max(0,i-2):i+3];n=np.isfinite(s).sum(0)
        out[i]=np.divide(np.nansum(s,axis=0),n,out=np.full(a.shape[1:],np.nan),where=n>0)
    return out

def load_features(pixel_dir,pred_dir,reference_dir,group):
    pred=load_predictions(pred_dir,group);out=[]
    subject_list=DEV if group=="dev" else EVAL
    for sub in subject_list:
        stem=sub+"-SideOverhead"
        if group=="dev":
            with np.load(reference_dir/(stem+".npz"),allow_pickle=False) as q:r=ref_elbows(q["points"])
        else:
            q=json.loads((reference_dir/(stem+".json")).read_text())
            if math.ceil(q["count"]/4)!=len(q["angles"]):raise ValueError("reference sample count")
            r=np.array([[a.get(k,np.nan) for k in KEY] for a in q["angles"]],float)
        for cam in (0,2):
            name=f"{stem}-{cam}"
            with np.load(pixel_dir/(name+".npz"),allow_pickle=False) as z:
                f=z["frames"];geo=z["geometry"];px=z["pixels"]
                if not np.array_equal(f,np.arange(len(r))*4):raise ValueError(f"frame mismatch {name}")
                if geo.shape!=(len(f),12,5) or px.shape!=(len(f),12,11):raise ValueError(f"bad features {name}")
                if not np.array_equal(z["sources"],["arm2d","body_direct","body_mirror"]):raise ValueError("unknown source order")
            ids=[f"{name}-{i}" for i in f]
            a=get_pred(pred,ids)
            smooth=avg5(a)
            for side in (0,1):
                # Canonical side-first ordering, then contralateral arm.
                order=[j*4+k for j in range(3) for k in [side*2,side*2+1,(1-side)*2,(1-side)*2+1]]
                g=geo[:,order,:].copy()
                g[:,:,1]*=(1-2*side) # x mirror normalization; no ID/view inputs
                angles=a[:,[side,1-side],:].reshape(len(f),-1)
                angle_context=smooth[:,[side,1-side],:].reshape(len(f),-1)
                base=np.column_stack([angles,angle_context,g.reshape(len(f),-1)])
                pix=px[:,order,:].reshape(len(f),-1)
                # Include all actual geometry and pixel features with missingness
                # preserved until training-only imputation.
                out.append(dict(name=name,subject=sub,cam=cam,side=side,frames=f,
                         y=r[:,side],candidates=a[:,side],base=base,pixels=pix))
    return out

def disagreement(a):
    z=band(a);return np.any(z==0,axis=1)&np.any(z==1,axis=1)
def matrices(records,with_pixels):
    X=np.vstack([np.column_stack([x["base"],x["pixels"]]) if with_pixels else x["base"] for x in records])
    y=np.concatenate([x["y"] for x in records])
    a=np.vstack([x["candidates"] for x in records])
    return X,y,a

def select_angles(a,target):
    z=band(a);out=a[:,0].copy()
    for i in np.flatnonzero(disagreement(a)):
        ok=(z[i]==target[i])
        if not np.any(ok):continue
        values=a[i].copy()
        base=out[i] if np.isfinite(out[i]) else np.median(values[np.isfinite(values)])
        distance=np.where(ok,np.abs(values-base),np.inf)
        out[i]=values[distance.argmin()]
    return out

def metrics(y,p):
    ref=np.isfinite(y);valid=ref&np.isfinite(p);yr=band(y);pr=band(p)
    high=ref&(yr==1);low=ref&(yr==0)
    err=np.sort(np.abs(y[valid]-p[valid]))
    def pct(x,d):return round(100*int(x)/int(d),2) if d else None
    return {"reference":int(ref.sum()),"scored":int(valid.sum()),
            "coverage_pct":pct(valid.sum(),ref.sum()),
            "category_agreement_scored_pct":pct((valid&(yr==pr)).sum(),valid.sum()),
            "category_agreement_all_pct":pct((valid&(yr==pr)).sum(),ref.sum()),
            "higher_risk_detection_all_pct":pct((high&valid&(pr==1)).sum(),high.sum()),
            "false_elevated_pct":pct((low&valid&(pr==1)).sum(),(low&valid).sum()),
            "missed_elevated_or_unavailable":int((high&(~valid|(pr!=1))).sum()),
            "mae_deg":round(float(err.mean()),3) if len(err) else None,
            "p90_nearest_rank_deg":round(float(err[math.ceil(.9*len(err))-1]),3) if len(err) else None}

def fit_predict(train,ev,with_pixels):
    X,y,a=matrices(train,with_pixels);V,w,b=matrices(ev,with_pixels)
    use=disagreement(a)&np.isfinite(y)
    if len(np.unique(band(y[use])))!=2:raise ValueError("missing training classes in disagreement frames")
    model=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler(),
                         LogisticRegression(C=.1,max_iter=500,random_state=42))
    t=time.perf_counter();model.fit(X[use],band(y[use]).astype(int))
    dt=time.perf_counter()-t
    # Fit and impute using development data only. Any candidate disagreement is
    # routed to an actual angle in the predicted category.
    target=model.predict(V);q=select_angles(b,target)
    assert np.array_equal(q[~disagreement(b)],b[~disagreement(b),0],equal_nan=True) # expected complete seqarm stream
    return q,{"train_disagreement_rows":int(use.sum()),"train_seconds":round(dt,3),"feature_count":X.shape[1]}

def run(a):
    train=load_features(a.dev_features,a.dev_predictions,a.dev_reference,"dev")
    ev=load_features(a.eval_features,a.eval_predictions,a.eval_reference,"eval")
    assert not {r["subject"] for r in train}&{r["subject"] for r in ev}
    _,y,cand=matrices(ev,False)
    geo,gmeta=fit_predict(train,ev,False);pix,pmeta=fit_predict(train,ev,True)
    pred={"frozen_seqarm":cand[:,0],"geometry_only_selector":geo,"pixel_augmented_selector":pix}
    # Same per-side row layout; aggregate independently within each camera
    # recording. Bilateral mean is just the historical component proxy.
    rows=[];offset=0;report={}
    for rec in ev:
        n=len(rec["y"]);sl=slice(offset,offset+n);offset+=n
        rows.append((rec,{k:v[sl] for k,v in pred.items()}))
    def summarized(group):
        return {k:metrics(np.concatenate([r["y"] for r,p in group]),np.concatenate([p[k] for r,p in group])) for k in pred}
    report["pooled_left_right"]=summarized(rows)
    for side in (0,1):
        report[KEY[side]]=summarized([(r,p) for r,p in rows if r["side"]==side])
    for sub in EVAL:
        report["subject:"+sub]=summarized([(r,p) for r,p in rows if r["subject"]==sub])
    for cam in (0,2):
        report["camera:"+str(cam)]=summarized([(r,p) for r,p in rows if r["cam"]==cam])
    by={}
    for r,p in rows:by.setdefault(r["name"],{})[r["side"]]=(r,p)
    br=[];bp={k:[] for k in pred}
    for v in by.values():
        (l,lp),(r,rp)=v[0],v[1]
        assert np.array_equal(l["frames"],r["frames"])
        br.append((l["y"]+r["y"])/2)
        for k in pred:bp[k].append((lp[k]+rp[k])/2)
    report["bilateral_mean"]={k:metrics(np.concatenate(br),np.concatenate(v)) for k,v in bp.items()}
    # Separate any-elbow elevated proxy; never average angles to infer that flag.
    any_ref=[]; any_pred={k:[] for k in pred}; all_ref=[]; all_pred={k:[] for k in pred}
    for v in by.values():
        (l,lp),(r,rp)=v[0],v[1]
        rr=np.column_stack([band(l["y"]),band(r["y"])])
        any_ref.append(np.max(rr,axis=1)); all_ref.append(rr)
        for k in pred:
            pp=np.column_stack([band(lp[k]),band(rp[k])])
            any_pred[k].append(np.max(pp,axis=1));all_pred[k].append(pp)
    ar=np.concatenate(any_ref); rr=np.vstack(all_ref)
    report["any_elbow_elevated"]={}
    for k in pred:
        ap=np.concatenate(any_pred[k]); pp=np.vstack(all_pred[k])
        good=np.isfinite(ar)&np.isfinite(ap); hi=ar==1;lo=ar==0
        def pct(x,d):return round(100*int(x)/int(d),2) if d else None
        report["any_elbow_elevated"][k]={"coverage_pct":pct(good.sum(),np.isfinite(ar).sum()),
            "any_elbow_agreement_pct":pct((good&(ar==ap)).sum(),good.sum()),
            "elevated_recall_all_pct":pct((hi&good&(ap==1)).sum(),hi.sum()),
            "false_elevated_pct":pct((lo&good&(ap==1)).sum(),(lo&good).sum()),
            "missed_elevated_or_unavailable":int((hi&(~good|(ap!=1))).sum()),
            "both_sides_exact_pct":pct(np.sum((rr==pp).all(1)),len(rr))}
    res={"scope":"Fixed development vs historical independent subjects; retrospective SideOverhead-only, not complete RULA or deployment validation",
         "dev_subjects":list(DEV),"evaluation_subjects":list(EVAL),
         "views":[0,2],"task":"SideOverhead","evaluation_recordings":len(by),
         "evaluation_frame_view_observations":sum(len(x) for x in br),
         "geometry_model":gmeta,"pixel_model":pmeta,
         "disagreement_fraction_pct":round(100*float(disagreement(cand).mean()),2),
         "pixel_finite_fraction_pct":round(100*float(np.isfinite(np.vstack([x["pixels"] for x in ev])).mean()),2),
         "metrics":report}
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False))
    print(json.dumps(res,indent=2))
def selftest():
    a=np.array([[58,64,65,66,65],[81,82,83,84,85],[104,98,94,93,96]],float)
    p=select_angles(a,np.array([0,1,0]))
    assert np.array_equal(p,[64,81,98])
    v=ref_elbows(np.array([[[0,0,0],[0,0,0],[1,0,0],[1,0,0],[1,1,0],[2,0,0]]],float))
    assert np.allclose(v,[[90,0]])
    m=metrics(np.array([50,90,50]),np.array([50,90,np.nan]))
    assert m["higher_risk_detection_all_pct"]==50 and m["coverage_pct"]==66.67
    print("EVALUATOR SELFTEST PASS")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--selftest",action="store_true")
    for f in ("dev-features","dev-predictions","dev-reference","eval-features","eval-predictions","eval-reference"):ap.add_argument("--"+f,type=Path)
    ap.add_argument("--out",default=Path("pixel-evidence-report.json"),type=Path);a=ap.parse_args()
    if a.selftest:selftest()
    if a.dev_features:run(a)

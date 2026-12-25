"""Replay one explicitly selected, single-camera component candidate on cached COMFI predictions.

No training, new models, video inference, or deployment. The component selection is
post hoc on previously inspected evidence, so the resulting metrics are descriptive.
Requires numpy; use ERGO_AUDIT_INPUT_DIR to point to the extracted artifact folders
from docs/ergonomic-outcome-audit.md. This is not a complete RULA/REBA calculator.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("ERGO_AUDIT_INPUT_DIR",".")).resolve()
spec=importlib.util.spec_from_file_location("audit",HERE/"posture-outcome-audit.py")
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
KEYS=("leftElbow","rightElbow","leftKnee","rightKnee","leftUpper","rightUpper","leftElevation","rightElevation","trunkPitch","trunkSide")
SOURCE_BY_KEY={k:("expanded" if k.endswith("Knee") else "blend") for k in KEYS}
REGIONS={k:v for k,v in audit.REGIONS.items() if k in ("upper_arm_max","lower_arm_mean","trunk_inclination","knee_flexion_max","left_elbow","right_elbow")}

def route(predictions,ids):
    # Never cross camera, subject, or frame; don't substitute 0 for missing.
    out={}
    for fid in ids:
        row={}
        for k,method in SOURCE_BY_KEY.items():
            v=predictions[method].get(fid,{}).get(k)
            if isinstance(v,(int,float)) and math.isfinite(v):row[k]=float(v)
        out[fid]=row
    return out

def joint_pattern(ref,pred,ids):
    keys=("upper_arm_max","lower_arm_mean","trunk_inclination","knee_flexion_max")
    a=[];b=[]
    for k in keys:
        get,band,_=REGIONS[k]
        a.append(audit.band_array(np.array([get(ref[x]) for x in ids]),band))
        b.append(audit.band_array(np.array([get(pred[x]) for x in ids]),band))
    a,b=np.array(a).T,np.array(b).T
    ref_complete=np.isfinite(a).all(1)
    complete=ref_complete&np.isfinite(b).all(1)
    exact=complete&(a==b).all(1)
    under=complete&(b<a).any(1)
    return dict(reference_complete=int(ref_complete.sum()),all_components_available=int(complete.sum()),all_four_exact=int(exact.sum()),any_component_underclassified=int(under.sum()),all_four_agreement_all_reference=float(exact.sum()/ref_complete.sum()),all_four_coverage=float(complete.sum()/ref_complete.sum()))

def run():
    ref={}
    for x in (17233121497,17233517117,17235696055,17232347221):
        q=json.loads((ROOT/str(x)/"temporal-reference.json").read_text())
        assert not set(q)&set(ref)
        ref.update(q)
    assert len(ref)==10072
    p=json.loads((ROOT/"17234629522"/"locked-predictions.json").read_text())
    assert all(set(p[k])==set(ref) for k in ("blend","expanded","full_base"))
    ids=sorted(ref)
    p["consolidated_candidate"]=route(p,ids)
    methods={}
    groups={"overall":ids}
    for task in ("Lifting","Crouching","SideOverhead"):
        groups[task]=[i for i in ids if i.split("-")[1]==task]
    for k,pred in p.items():
        if k not in ("full_base","expanded","blend","consolidated_candidate"):continue
        report={}
        for label,ii in groups.items():
            z={}
            for r,(get,band,th) in REGIONS.items():
                a=audit.band_array(np.array([get(ref[i]) for i in ii]),band)
                b=audit.band_array(np.array([get(pred[i]) for i in ii]),band)
                z[r]=audit.calc(a,b,th)
            report[label]={"components":z,"four_component_pattern":joint_pattern(ref,pred,ii)}
        methods[k]=report
    # Explicit no-fabrication / frame-isolation regression.
    probe=route({"blend":{"a":{"leftElbow":None},"b":{"leftElbow":40}},"expanded":{"a":{"rightKnee":33},"b":{"rightKnee":float("nan")}}},["a","b"])
    assert probe=={"a":{"rightKnee":33.0},"b":{"leftElbow":40.0}}
    for k,report in methods.items():
        print(k,report["overall"]["four_component_pattern"])
        for r,z in report["overall"]["components"].items():
            print(r,round(100*z["coverage"],1),round(100*z["agreement"],1),round(100*z["elevated_detection_all_reference"],1))
    out={"scope":"cached COMFI same-cohort descriptive component replay; no new inference or independent validation", "source_run":50306145961,"source_artifacts":[17234629522,17233121497,17233517117,17235696055,17232347221],"source_by_measurement":SOURCE_BY_KEY,"reference_observations":len(ids),"methods":methods,"limitations":["Existing full-body candidates depend on upstream RTMW3D-related assets; commercially permitted deployment not established.","No neck, wrist, force, coupling or other full assessment inputs validated.","Separate seqarm cohort cannot be merged at the frame level.","Do not deploy or claim whole-assessment accuracy from this report."]}
    (ROOT/"ergobuild-outcome-candidate.json").write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":run()

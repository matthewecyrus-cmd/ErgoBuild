"""Score frozen temporal-arm predictions using the unchanged comfi-report.py."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("pred",type=Path)
    ap.add_argument("baseline",type=Path)
    ap.add_argument("--report-script",type=Path,default=Path(__file__).with_name("comfi-report.py"))
    ap.add_argument("--output",type=Path,default=Path("temporal-work"))
    args=ap.parse_args()
    root=args.output.resolve()
    out=root/"benchmark-work"
    out.mkdir(parents=True,exist_ok=True)
    baseline=json.loads(args.baseline.read_text())
    pred=np.load(args.pred,allow_pickle=False)
    rows=baseline["rows"]
    if len(rows)!=689 or not all(r["subject"]=="4827" and r["task"]=="Crouching" and r["camera"]==0 for r in rows):
        raise ValueError("Only the frozen Crouching camera 0 development trial is authorized")
    if not np.array_equal(pred["frames"],[r["frame"] for r in rows]) or int(pred["sourceFPS"])!=40:
        raise ValueError("Native frame alignment mismatch")
    angles=pred["rightElbow"]
    for r,a in zip(rows,angles):
        r["baselineHeavyAngle"]=r["actual"].get("rightElbow")
        r["actual"]={"rightElbow":float(a)} if np.isfinite(a) else {}
        r["actualRaw"]=dict(r["actual"])
        r["fit"]={}
        r["accepted"]=bool(np.isfinite(a))
        r["review"]=[]
        r["automaticFlags"]=[] if r["accepted"] else ["no_feasible_depth_branch"]
        r["model"]="temporal-arm-fixed-length-v0"
    baseline["model"]="temporal-arm-fixed-length-v0"
    baseline["scope"]="Development trial only, numeric coverage is not validated autonomous acceptance. No reference-derived parameters."
    (out/"results.json").write_text(json.dumps(baseline,indent=2,allow_nan=False))
    subprocess.run([sys.executable,str(args.report_script.resolve())],cwd=root,check=True)
    report=json.loads((out/"report.json").read_text())
    current=report["overall"]["rightElbow"]
    strict={"MAE_deg":5,"P90_deg":10,"coverage":.95,"bandAgreement":.85}
    check={"MAE":current["mae"]<=strict["MAE_deg"],
           "P90":current["p90"]<=strict["P90_deg"],
           "numericCoverage":current["coverage"]>=strict["coverage"],
           "bandAgreement":current["bandAgreement"]>=strict["bandAgreement"]}
    row=rows[344]
    comparison={"strictTargets":strict,"passesStrictTargets":all(check.values()),"checks":check,
                "frame344":{"reference":row["expected"]["rightElbow"],"heavy":row["baselineHeavyAngle"],"temporal":row["actual"].get("rightElbow")},
                "temporal":current,"scope":"Right elbow only; 689 development frames. The score agreement is uninformative here because reference angles are all outside the 60-100 degree band."}
    (out/"comparison.json").write_text(json.dumps(comparison,indent=2,allow_nan=False))
    print("TEMPORAL_COMPARISON",json.dumps(comparison))
if __name__=="__main__":
    main()

"""Frozen retrospective single-camera arm-routing experiment.
No production release; source estimator checkpoint clearance remains unresolved.
This module routes angles only, not complete ergonomic scores.
"""
import math,json
from pathlib import Path
from typing import Mapping,Optional
METHODS=("seqarm","limb","compact","celbow","delbow")

def load_policies(path):
    p=json.loads(Path(path).read_text())["policies"]
    if set(p)!={"leftElbow","rightElbow"}:raise ValueError("unexpected policy")
    for q in p.values():
        if q["selected_mode"]!="conservative_boundary" or set(q["estimator_weights"])!=set(METHODS):raise ValueError("unexpected weights")
        if any(not math.isfinite(w) or w<=0 for w in q["estimator_weights"].values()):raise ValueError("invalid weights")
    return p

def route(values:Mapping[str,Optional[float]],policy):
    # Caller supplies five same-frame, same-camera outputs; no camera fusion.
    finite={k:float(values[k]) for k in METHODS if values.get(k) is not None and math.isfinite(float(values[k]))}
    if not finite:return None
    weights=policy["estimator_weights"]
    used=sorted(((weights[k],k,v) for k,v in finite.items()),key=lambda x:-x[0])
    if len(used)>=2:
        w1,k1,v1=used[0];w2,k2,v2=used[1]
        risk=lambda x: not 60<=x<=100
        if risk(v1)!=risk(v2) and w1-w2<=.35:
            return v1 if risk(v1) else v2
    return sum(w*v for w,k,v in used)/sum(w for w,k,v in used)

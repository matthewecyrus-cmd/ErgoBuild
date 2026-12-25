"""Offline DAViD Base ONNX CPU compatibility smoke test (not accuracy validation).

Source code/model-card revision: microsoft/DAViD@20a3eb66f61d0e1caff42489c6775e142179bd46
Release: depth-model-vitb16_384.onnx; official model and runtime MIT.
Task-specific training: SynthHuman (CDLA-Permissive-2.0); publication asserts
synthetic human training. The model card says pretrained backbone=True,
but does not name its initialization or training data. This remains an open
deployment/accuracy-benchmark provenance gate. This job uses synthetic input
only, no COMFI, no employee video, no reference or production changes.
"""

import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time
import numpy as np
import onnxruntime as ort

p = Path("david-base.onnx")
out = Path("david-smoke")
out.mkdir(exist_ok=True)
with p.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
options = ort.SessionOptions()
options.intra_op_num_threads = min(4, os.cpu_count() or 1)
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

t0 = time.perf_counter()
session = ort.InferenceSession(str(p), sess_options=options, providers=["CPUExecutionProvider"])
load_seconds = time.perf_counter() - t0
assert session.get_providers() == ["CPUExecutionProvider"], session.get_providers()

inp = session.get_inputs()[0]
assert inp.type == "tensor(float)", inp.type
print("INPUT", inp.name, inp.shape, inp.type, flush=True)
print("OUTPUTS", [(x.name,x.shape,x.type) for x in session.get_outputs()], flush=True)
print("CPU session load seconds", load_seconds, flush=True)

# DAViD model card: float32 BGR, NCHW, [0,1], 512x512. Already square,
# so no resize or replicated padding is needed for this synthetic input.
x,y = np.meshgrid(np.linspace(0,1,512,dtype=np.float32),np.linspace(0,1,512,dtype=np.float32))
a = np.stack([x,y,.5+.45*np.sin(12*x)*np.cos(12*y)])[None].astype(np.float32)
b = a[:,:,::-1,:].copy()
times = []
outputs = []
for i in range(5):
    t = time.perf_counter()
    z = np.asarray(session.run(None, {inp.name: a if i%2 == 0 else b})[0])
    elapsed = time.perf_counter() - t
    assert z.shape in [(1,512,512),(1,1,512,512)], z.shape
    assert np.isfinite(z).all()
    assert np.ptp(z) > 1e-7, "Degenerate output"
    times.append(elapsed)
    outputs.append(z)
    print(f"CPU inference {i}: {elapsed:.3f}s shape={z.shape} range=({z.min():.5g}, {z.max():.5g})", flush=True)
assert not np.allclose(outputs[0],outputs[1]), "No response to input difference"
assert np.allclose(outputs[0],outputs[2], rtol=1e-4,atol=1e-5), "Repeated input inconsistent"
median = float(np.median(times[1:]))
report = {
 "scope":"Synthetic-input CPU runtime smoke only; no joint-angle accuracy claim",
 "model_url":"https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/depth-model-vitb16_384.onnx",
 "model_bytes": p.stat().st_size, "model_sha256":digest,
 "source_revision":"20a3eb66f61d0e1caff42489c6775e142179bd46",
 "license":"MIT, publisher explicitly covers model and runtime",
 "training_dataset":"SynthHuman, CDLA-Permissive-2.0",
 "pretrained_backbone_provenance":"unresolved; full accuracy benchmark and deployment not yet cleared",
 "providers":session.get_providers(), "platform":platform.platform(),
 "ort_version":ort.__version__, "threads":options.intra_op_num_threads,
 "cpu_count":os.cpu_count(), "load_seconds":load_seconds,
 "inference_seconds":times, "median_after_warmup":median, "approx_fps":1/median,
 "estimated_seconds_per_minute_at_40hz":2400*median,
 "estimated_seconds_per_minute_at_10hz":600*median,
 "max_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
 "input_shape":inp.shape, "output_shape":list(outputs[0].shape),
 "finite_nonconstant_outputs":True, "repeatable":True
}
(out/"cpu-smoke.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2),flush=True)

# CPU temporal arm reconstruction: development experiment v0

No new checkpoint, video extraction, model training, GPU, or production change.
One native-rate development trial, COMFI 4827 Crouching camera 0. The source
image dimensions are 1280x720; no reference camera calibration is used in
inference. The prediction job never obtains the COMFI reference artifact.
Both SideOverhead MeTRAbs jobs remain independent and unchanged. Other recordings
are deliberately not evaluated by this development branch.

The solver uses cached Apache-2.0 Heavy observations, NumPy and SciPy (BSD
licenses). It estimates weak-perspective scale from the torso and constant
limb lengths from high-confidence per-segment Heavy observations. It evaluates
both depth signs of each bone, enforces 0–150° included flexion, and chooses
a temporally consistent branch using dynamic programming. It does not impose
a true 3D anatomical hinge axis or calculate humeral/forearm twist. Scalar
angle limits cannot by themselves identify depth sign. The inferred scale
and lengths are not calibrated metric measurements. No numerical confidence
guarantee is made.

Native-rate results from the local execution with the existing COMFI report:

| Metric | Heavy | Temporal v0 |
|---|---:|---:|
| MAE | 29.926 | 22.690 |
| nearest-rank P90 | 42.065 | 42.382 |
| numerical coverage | 100% | 100% |
| RULA lower-arm band agreement | 100% | 100% |
| frame 344 angle (reference 46.480) | 5.316 | 3.332 |

The trial fails 5° MAE and 10° P90. Band agreement on this clear recording is
not discriminative (all reference flexions lie outside the 60–100° band).
The projected forearm is longer than the estimated fixed length in 96.8% of
observations under the weak-perspective scale, which must be clipped to preserve
length. This exposes inconsistent input geometry, not proof that a more
complete reconstruction is impossible. The next experiment should estimate
camera projection and anatomical lengths jointly over the complete sequence
without access to reference labels, and evaluate the frozen solver on separate
recordings. Do not adjust offsets to the COMFI reference or treat numerical
coverage as validated autonomous measurements.

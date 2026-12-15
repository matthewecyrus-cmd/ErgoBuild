# ErgoKit v7 — segment geometry and reference benchmark

## Development scope

Base: v6 RNLE (f37ede97d4fc915b76c922e0dc33c3753eaf36ec). All v5 worksheet calculators and v6 measured RNLE inputs are preserved. v7 is a candidate geometry engine, not a validated musculoskeletal reconstruction. The v6 legacy geometry remains available for parity and fallback; unsupported v7 estimates are flagged, not silently declared neutral.

### Geometry
- Pelvis heading from horizontal hip-right minus hip-left; orthonormal thorax basis using hip/shoulder midpoints and shoulder transverse axis.
- Signed trunk sagittal inclination, lateral inclination, and relative shoulder/pelvis twist using minimal-rotation transport to separate tilt from axial orientation. Global yaw does not change these angles in ideal geometry.
- Signed shoulder sagittal projection and lateral component relative to thorax, independent left/right limb flexion; total upper-arm elevation is recorded separately. Near pure coronal reach has no stable sagittal projection and is flagged for manual review.
- Signed facial-axis pitch relative to thorax and assumed gravity; head lateral and axial orientation proxies. Facial axis is not a calibrated cervical spine angle.
- Elbow/knee adjacent-segment bends use zero-straight convention. Forearm crossing/outside-body is an approximate modifier; axial forearm rotation, wrist flexion vs deviation, shoulder elevation, arm support and leg loading still require confirmation.
- Manual static overrides are separate from underlying measurements. Signed upper-arm overrides accept extension as negative.
- Gravity defaults to the camera's up axis. The geometry API can accept an independently measured up vector, but automatic camera tilt calibration is NOT implemented in the application. Level the camera. MediaPipe world coordinates are model estimates, not calibrated motion-capture data.
- No inverse kinematics, joint-center optimization, learned error calibration, automatic occlusion reconstruction or independent end-to-end measurement validity claims are made here.

## References
ISB local coordinate-frame principles: Wu et al., 2002, J Biomech 35:543–548, DOI 10.1016/S0021-9290(01)00222-6; Wu et al., 2005, J Biomech 38:981–992, DOI 10.1016/j.jbiomech.2004.05.042. This implementation is inspired by these principles but cannot claim ISB compliance because model landmarks are not anatomical bony markers.
MediaPipe Pose Landmarker output documentation: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker .

## QA export and independent benchmark

From a v7 session report, select **QA data**. Only distinct RULA/REBA peak frames are retained with metric Y-up landmarks. The export contains coordinates, source time, estimates, and EMPTY expected fields; no names, task name, department or footage. Coordinate data can nevertheless be personal biometric-like data: handle it according to workplace policy. The capture is not a reference dataset until independent measurements are added. Never copy the estimated values into expected.

After filling independent reference angles with compatible conventions, run:
```sh
pnpm install --frozen-lockfile
node scripts/benchmark-geometry.mjs benchmarks/synthetic-neutral.json
node scripts/benchmark-geometry.mjs references.json results.json
```

Input schema: ergokit-segment-reference-v1, provenance synthetic / mocap-landmarks / cv-vs-independent-reference, array of unique frame ids, group labels, 33 finite metric Y-up landmark records with visibility 0..1, optional measured gravity-up vector, and at least one expected angle per frame. Use visibility 0 for missing landmarks and finite placeholder coordinates; 1 for genuinely observed reference coordinates. See benchmarks/synthetic-neutral.json. Angle keys and result schema are in client/src/lib/geometry-benchmark.ts.

Output reports MAE, RMSE, signed bias, P90 absolute error, fraction within 10 degrees, availability coverage and review counts overall and by group. Error is conditional on available estimates; missing estimates are counted explicitly. This script does not run CV inference; a CV benchmark requires independently measured references paired with actual model outputs. Synthetic regression tests demonstrate mathematical correctness for ideal coordinates only.

## Field gate and next development

Rerun existing static clips first (standing, seated, moderate bend, deep squat, both overhead reaches). Compare angle conventions, signed direction, per-joint evidence and coverage. Collect additional known extension, lateral bend, body turn versus trunk twist, and asymmetrical reach cases; do not conflate a synthetic result with field accuracy. Reference measurement requires independent annotation/mocap, not the software's own estimate.

Next: calibrated camera gravity, subject-specific calibration and segment-length consistency; validated head/hand axes and alternative pose models; dynamic sequence inference and duration-aware exposure; independently acquired CV-vs-reference datasets stratified by joint, camera view, worker and PPE. RNLE multitask methods remain outstanding. Clinical/occupational validation and commercial parity have not been established.

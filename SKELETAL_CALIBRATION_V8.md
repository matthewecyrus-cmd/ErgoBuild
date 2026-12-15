# ErgoKit v8 — subject-local skeletal consistency and constrained diagnostic reconstruction

Base: v7 (d9ab60cb2be0a8c9e0024dcfd3422d66c9921592). Prior scoring, RNLE, segment geometry and benchmark tools are retained. Branch: field-qa-v8-calibration.

## Scope and design
MediaPipe world landmarks are model-derived metric coordinates, not independently calibrated anatomical joint centers. See https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker . Segment consistency is a useful internal quality signal but cannot prove angle accuracy. The new references are per capture/subject, not anthropometric measurements or population templates.

- Estimate left and right upper-arm, forearm, thigh and shank lengths, plus shoulder and hip width, independently. No forced bilateral symmetry.
- Require minimum 0.8 visibility in metric and available image landmarks. Sample at least 250 ms apart. Reference requires at least nine observations, relative median absolute deviation <= 8%, and >=80% of samples within 15% of median. Each stable reference freezes. Stop acquisition after 10 seconds or bounded sample counts; missing/unstable references remain unverified. Repeated photo-derived video frames are not independent measurements.
- Review deviation >=20%, severe deviation >=40% relative to reference. These are provisional engineering thresholds, not empirically validated probability or injury thresholds. Mark affected joint evidence, without silently changing or discarding candidate scores. Manual confirmed angles remain separate.
- Video calibration resets on every analysis. Live calibration resets at recording start, camera restart/stop and after a gap over two seconds. One continuous worker per capture is assumed; no person re-identification.
- Live scoring uses raw metric coordinates, not the application EMA (retained for the overlay); no normalized image-depth substitution. This removes one source of peak attenuation but live session storage still subsamples snapshots; brief events are not guaranteed to be captured.

## Shadow reconstruction (never used in scoring)
1. Direction-preserving length projection: hold proximal shoulder/hip, enforce reference lengths along the observed directions, maximum length deviation 15% and maximum point displacement 6 cm. This preserves limb bend angles and provides a consistency diagnostic only.
2. Analytic two-link inverse kinematics: fix observed shoulder/wrist or hip/ankle endpoints, solve the intersection of spheres with the two reference radii, choose the point nearest the observed elbow/knee on the feasible circle. Reject missing/severe observations, >30% relative length difference, infeasible or ambiguous geometry, and >6 cm correction. Record fitted angles and applied edges separately from raw scores. The fitted geometry is not a validated correction and may amplify endpoint/length bias. This is not full-body musculoskeletal IK or occlusion reconstruction.

Synthetic tests verify length preservation, immutability of raw coordinates, bilateral independence, temporal reset, occlusion and failure states, rapid rotation invariance, exact noisy-elbow recovery, and that original scores remain unchanged. The first static observations and all unstable estimates remain reviewable. The actual UI/PDF and peak QA JSON carry reference availability, review counts and fitted diagnostics. Nonpeak frames retain compact quality flags to limit storage.

## Validation and limitations
No independent field data was evaluated in this pass. The camera is still assumed level; physical scale and gravity calibration, head/wrist anatomical axes, model accuracy, person tracking, end-to-end runtime, exposure time resolution and independently verified reference datasets remain outstanding. For the next development phase compare raw versus constrained estimates against external references before allowing any fitted angle into scoring. Add controlled camera-gravity calibration and then improve dynamic sampling and exposure estimates. NIOSH multitask remains outstanding. Commercial equivalence has not been established.

CI source commit: 1ce2500ea4579cc489e8f551d83fba55c8545874. Workflow: https://github.com/matthewecyrus-cmd/ErgoBuild/actions/runs/49656439627 .

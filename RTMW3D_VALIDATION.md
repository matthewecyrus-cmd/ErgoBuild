# RTMW3D experimental branch
Single-camera, browser inference only. Production release, scoring, UI and existing standalone build are unchanged. This supersedes the uploaded scaffold.
- Uses MediaPipe EfficientDet-Lite0 only for person detection, ONNX Runtime Web WASM for RTMW3D-X pose. No external request is allowed during browser evaluation.
- SimCC X/Y are **pixels**, Z is relative metric depth. Upstream codec maps Z to ±2.1744869 m; X and Z have equal tensor widths. The pinned export order is X/Y/Z, with named output axes preferred.
- Two **unvalidated** reconstruction hypotheses: pinhole with assumed focal/root distance; crop-height scaling with nominal 2 m extent. Both are hypotheses, not camera calibration. No fitted correction coefficients.
- Min(X,Y) score is a proxy, not calibrated visibility. Missing landmarks are NaN and zero confidence. Multiple-person detections are rejected.
- The first workflow runs the two development participants (1012/1118), not a final holdout. Existing sparse frames cannot validate temporal filtering. No filter/constraint ablation or production VideoUpload selector is enabled before raw geometry is evaluated.
- Evaluation reports MAE, P90, coverage, bias and posture-band agreement by task/view/subject; thresholds 5°, 10°, 95% unchanged. A successful CI process is not an accuracy pass.
- Model weights/runtime fetched on CI build host; all evaluation assets are local. No claim of a finished offline HTML package. No final accuracy, full score agreement or physical workstation validation claimed.
- References: https://github.com/Tau-J/rtmlib/blob/main/rtmlib/tools/pose_estimation/rtmpose3d.py and https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose3d (Apache-2.0).

## Coverage experiment
The first run (49789903035) produced 57/144 usable RTMW3D frames. A second crop candidate uses the already-computed MediaPipe Full 2D body keypoints, not its depth or reference labels, to construct a person crop for RTMW3D. This is a single-camera hybrid candidate, not a claim of accurate identity tracking. Its latency includes Full detection. Strict EfficientDet remains as an unchanged comparator. Report zero vs multiple detections by task and camera and log paired errors. Both candidates are development only; no production enablement.

# ErgoKit — Release Candidate 1

## Start here
1. Extract the entire ZIP to a local folder.
2. Double-click **ErgoKit.html** to open it in a recent Chrome or Edge browser. No installation, account, or internet connection is required.
3. Choose Video Analysis, upload a short representative clip of one worker, and set the task context. Use a stable, level camera and keep the entire body visible. Choose 3 Hz for slow/static tasks, 6 Hz for moving tasks, or 10 Hz for brief motions. Higher sampling increases processing time.
4. Analyze Video. Review the report, peak frames and individual evidence. Confirm actual force, support, exertion, activity and worksheet inputs; do not assume missing data are zero.
5. Export PDF for your records. Use QA data to retain peak geometry evidence. Reports are saved locally in the browser's IndexedDB. Keep this file in the same location and use the same browser profile; browser storage clearing, private mode and moving the file can affect availability. Save important reports externally.

## What is included
RULA/REBA candidate scoring with independent worksheet calculators, 2017 Revised Strain Index with measured inputs, 2021 RNLE single-task assessment with explicit applicability and measured geometry; local pose and hand models; signed segment geometry; subject-local skeletal consistency checks; diagnostic two-link reconstruction; sampled duration by score band; report export and local video playback. All embedded inference assets are local. The HTML is intended for offline screening and assessor review.

## Scope
The release is a functional screening application, not a certified or independently validated measurement instrument. Automated scores are candidates until reviewed. Do not use it as a substitute for an ergonomist, a force measurement or an independently validated clinical assessment. Camera roll may be corrected from a measured vertical reference; camera pitch, perspective and physical distance require separate calibration. Time-weighted exposure summarizes sampled clips only; missing time is explicit and there is no shift extrapolation. Multi-task lifting and automatic exertion estimation are not included. Constrained limb fits remain diagnostic. See ASSESSMENT_METHODS.md, BIOMECHANICS_V7.md and SKELETAL_CALIBRATION_V8.md for engineering details.

## Privacy and verification
No employee images are needed for the automated build smoke test; it uses the public MediaPipe Android sample photograph converted locally to a short clip. This checks functionality, not accuracy. The artifact includes a checksum. Local data remains subject to workplace policy. Browser and OS support may vary; test on the intended workstation before use.

# ErgoKit release hardening — audit and verification
Baseline: complete tracked source snapshot at 6e8e9d61639e45bdf7c0ed7b4058dea6610816a8, derived from the holdout validation branch. Scope: browser-first offline assessment, reporting/storage/UI, desktop shell and validation workflows. Protected: published RULA/REBA/RSI/RNLE scoring implementations, source-time Full-model upload inference, skeletal QA, PDF/JSON formats, historical records, locked dependencies, main and RC1 branches.

| Finding | Root cause | Shared dependency / resolution |
|---|---|---|
| Action status lost on navigation/export | Report held a local copy instead of authoritative record | SessionProvider owns updates; reports and PDF consume the saved record. |
| Records silently dropped at 100 and stale windows overwrite records | Array truncation and unconditional database replacement | Remove cap; transactional read/merge/write changes. Existing schema retained. Same-record concurrent edits remain last-writer-wins. |
| Video DB connections not closed and transaction abort ignored | Per-operation IDB handles not finalized | Close connections in finally; resolve after commit. |
| Fake settings success, default sample company and assessors, ineffective alerts and risk settings | No persistence or consumer; offline app has no email service | Real workspace defaults persisted and used in new video forms; unsupported network alerts and editable published thresholds replaced with explanatory information. |
| Report selection/export mismatch, mock contamination | Automatic mock fallback, unrelated baseline fallback, export silently truncated | Explicit demo mode, no real-data substitution, shared selection and export, missing comparison guard. |
| Replay stale when route changes, false skeleton across missing intervals | Reused component state, interpolation over missing buckets | Key replay by session ID, reject long interpolation gaps, elapsed timeline. |
| Camera retry/stop/unmount races and hidden recording | Async model/camera lifecycle, recording owned by context | Guard start, generation cancellation, stop on navigation and errors, close model/stream, reset overlay. |
| Video cancellation during model load, file URLs and model resources leaked | Missing cancellation identity and cleanup | Generation checks, decoded-file guard, cleanup and URL revocation. Freeze motion profile and metadata at run start. |
| Overlay aspect swap and live colors inconsistent | Guessing rotation from container ratio and recalculating geometry from image-space data | Actual decoded dimensions and scored snapshot for live colors. |
| RSI incorrectly displayed as /100 and threshold precision lost | Legacy normalized presentation and rounding | Unbounded index, threshold reference 10, preserve measured index. |
| ID collision, unsafe low confidence body-region indicators | Timestamp-only IDs, incomplete review gating | Add unique suffix; suppress flagged elbow indicators. |
| Electron traversal prefix and overly broad development egress | Unbounded prefix matching | Path boundary and strict local app navigation. |

## Scientific accuracy gate (separate)
Held-out COMFI run 49692096249: 144 frames, two unseen participants, 16 candidate methods. No candidate passes all ten joint criteria. Raw full-model elbow MAE 31.44/32.77 degrees; calibrated heavy 9.65/13.18 degrees with 86.1%/61.8% availability. Best candidates pass only one of ten final gates. Do not activate fitted coefficients or advertise commercial accuracy. These are measurement-model limitations, not defects solved by UI changes. No validated full RULA/REBA assessor agreement, wrist/head reference or Windows workstation test is claimed. Preserve verified RC1 while hardening.

## Release verification
The workflow runs existing tests, TypeScript, benchmark smoke, offline bundle build, network-isolated browser workflow, settings reload, report selection, corrective-action persistence, QA/PDF exports and assessment reload. An artifact is not considered verified unless that workflow passes. A simulated camera exercises live capture but not a physical device. All possible UI sequences and exhaustive defect absence cannot be proved by automated smoke checks.

# ErgoKit audit remediation, pass 2

Base: the corrected archive, commit `5e3abebd268f7bcd23727fae1513d694b86cd31b`. Remote main was at its parent `01fe6f95d6790473b7a74b62523da5c309853cf1`. This branch includes both audit passes.

## Changes
- EK-013: all new knee measurements use flexion from straight (0 degrees). Display ranges are screening bands, not clinical safety thresholds. Motion profiles do not clamp genuine poses. Older records have an ambiguous convention and are labeled legacy; reassess them rather than silently converting historical scores.
- EK-014: RNLE Tables 5 and 7, height-specific frequency and coupling, interpolation, horizontal/vertical/distance/asymmetry bounds. Zero RWL is marked N/A with high concern, not a fabricated finite LI. Numeric N/A is not treated as an acceptable lifting index in the reporting displays. The current inputs still represent the origin only; destination-specific H/A and significant control, recovery time/duration, eligibility (two-handed lifting, etc.) require assessor verification and further UI work. This is not a complete multi-task RNLE implementation. Reference: NIOSH publication 94-110 (2021 revision), https://www.cdc.gov/niosh/docs/94-110/default.html .
- EK-015: record the peak RULA image in the same frame callback as the sample, with first-peak tie handling. Failed captures are not substituted with earlier images; old image captions are explicitly unverified. Runtime synchronization and portrait-video behavior still need verification.
- EK-016/017: sample only newly inferred frames; track attempted vs accepted samples; do not score a raw pose while displaying clamped joint measurements. Rejected pose samples reduce coverage. Invalid live camera poses clear the prior displayed scores. Plausibility limits and camera thresholds still require field validation with real videos, particularly for extreme but valid motion and occlusion.
- EK-018: retention evictions and manual deletions schedule video cleanup after metadata persists; show failure feedback. Existing orphan videos can be removed with Clear All. IndexedDB deletion/transaction behavior still needs browser testing.
- EK-019: live recording preserves the entire sampled sequence, rather than a rolling 300-frame buffer. Synchronous finalization avoids React updater side effects. Long sessions may exceed localStorage quota; existing visible persistence error remains. Moving large session data to IndexedDB is recommended before operational release.

## Verification performed
- 7 new targeted tests executed against actual transpiled TypeScript via Node's test/assert runner (minimal Vitest assertion adapter because dependencies were not installed): all passed.
- Strict type check of `ergo-engine.ts` and `pose2sim-engine.ts`: passed.
- Syntax check of changed TypeScript/TSX files: passed.
- Full dependency installation, Vitest suite, React/browser integration, Electron build/offline gate, Windows hardware/camera/portrait replay, long-session storage and privacy tests have NOT been run in this environment. Draft branch, not release-ready. Do not merge or distribute until verified.

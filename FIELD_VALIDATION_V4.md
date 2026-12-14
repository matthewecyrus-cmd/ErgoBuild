# Field QA v4 candidate (EK-033–039)

Preserve v3 fixed 3 Hz source-time sampling. Static field evidence: 144/144 samples accepted across eight distinct postures versus 85/144 originally; duplicate seated/squat exports were not counted twice. All v3 reports were static images repeated in video containers, not motion validation. The seated exports still said support not confirmed; this does not establish a persistence bug. No employee images or PDF reports are committed.

- Hand Landmarker, pinned model vendored and embedded offline; 21-point palm axis uses MCP joints rather than curled fingertips. Match detections to pose wrist by pixel distance; reject ambiguous, small or inconsistent geometry. Hand/pose world coordinates have different origins, so only compare directions; agreement is a QA gate not accuracy proof. No hand-specific model in live mode yet.
- Facial eye-to-mouth axis estimates head pitch separately from shoulder-ear neck axis; uncalibrated cervical estimate, not clinical ROM.
- Per-joint minimum visibility, evidence source and review reason. Overall accepted coverage is distinct. Unverified wrist and neck indicators are withheld, not treated as zero risk.
- Score each arm separately rather than average elbows and combine worst shoulder/wrist; no elbow-height-as-shrug proxy. Preserve existing approximate lookup tables. Candidate scores and sensitivity to selected unresolved inputs are provisional; ranges are neither clinical bounds nor statistical confidence intervals. RULA wrist twist and other worksheet details need independent verification.
- Optional assessor-confirmed whole-clip static angle overrides only. Freeze task configuration at analysis start; reset seated support/manual inputs on new uploads. Verify seated support persists into reports.

## Retest
Start with 02 seated (enable support explicitly), 04 forward bend (wrist), 06 overhead (head). Confirm 18 scheduled and accepted per 6 seconds; record hand matches, pose/manual source, score ranges, head-axis estimates. Manual hand and cervical references still required. Head pitch is new and not interchangeable with the old shoulder-ear vertical measure. True video and live camera runtime tests and full independent scoring worksheet checks remain release gates. Do not merge main.

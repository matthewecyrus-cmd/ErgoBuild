# ErgoKit

**Markerless ergonomic risk assessment for the manufacturing floor.**

ErgoKit is a self-contained, fully offline Windows desktop application that turns an ordinary
video of a worker performing a task into a documented ergonomic risk assessment. It estimates
the worker's posture on-device using computer vision and computes the standard **RULA** (Rapid
Upper Limb Assessment) and **REBA** (Rapid Entire Body Assessment) scores automatically — no
wearable markers, no cloud service, and no data leaving the machine.

Built for a controlled / export-controlled (ITAR-adjacent) environment where SaaS tools are not
permitted.

---

## What it does

- **Upload a video** (or use the live webcam mode) of a task being performed.
- **On-device pose estimation** tracks the worker's joints frame by frame.
- **Automated RULA & REBA scoring** using validated worksheet logic.
- **Per-body-region risk breakdown** and a **risk-over-time timeline**.
- **Task configuration** (load weight, repetition rate, coupling, duration) that feeds the scores.
- **Session history** and **PDF report export** for recordkeeping.

## Intended users

A small number of health/wellness and EHS staff performing ergonomic assessments. It is an
assessor's aid, not an employee-facing system: video is a task recording used only to compute
posture scores.

---

## Security posture

ErgoKit is designed to run in an air-gapped, on-premises environment:

- **No network at runtime.** All AI models and assets are bundled; nothing is downloaded.
- **No telemetry / no phone-home.** Egress is blocked at the application layer.
- **Local only.** Video and results stay on the workstation.
- **Minimal permissions.** Camera access only (for live capture).
- **Verifiable.** A build-time gate (`scripts/verify-offline.mjs`) scans the packaged output and
  fails the build if any external network reference is present. See `ONPREM_BUILD.md`.

## Technology

Conventional, auditable application stack — no proprietary runtime required to build or run:

- **UI:** React + TypeScript (Vite)
- **Desktop shell:** Electron (custom local `app://` protocol; hardened, offline)
- **Pose estimation:** MediaPipe Tasks (BlazePose), vendored locally
- **Scoring engine:** `client/src/lib/pose2sim-engine.ts` — a validated RULA/REBA implementation
  with a parity test (`client/src/lib/__tests__/pose2sim-engine.parity.test.ts`) locking it to
  published worked-example results.

## Build

One-time, on a machine with internet:

```bash
pnpm install
pnpm run vendor:all      # vendor pose models + fonts locally
```

Produce the Windows app (no internet needed once vendored):

```bash
pnpm run dist:win        # runs the build, the offline-verification gate, then packages
# → release/ErgoKit-Setup-<version>.exe      (installer)
# → release/ErgoKit-<version>-portable.exe   (portable, no install)
```

Full build and hardening details are in **`ONPREM_BUILD.md`**.

---

## Provenance

ErgoKit was designed and directed by the site Health & Wellness Coach and developed with
AI-assisted tooling. The result is standard, human-readable React/TypeScript and Electron source
code that is fully auditable and does not depend on any AI vendor's runtime to build or operate.

## Status

Working prototype complete. Verified to run fully offline and to reproduce published RULA/REBA
worked-example scores. Under review for a supported, IT-sanctioned deployment.

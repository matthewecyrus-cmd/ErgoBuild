/**
 * pose2sim-engine.ts — RULA/REBA scoring engine with published-methodology-exact
 * lookup tables and pure worksheet-level scoring functions.
 *
 * Architecture:
 *   1. Pure scoring layer: scoreRula(), scoreReba() accept worksheet-level inputs
 *      and perform only table lookups — zero CV dependency.
 *   2. Angle-to-worksheet mappers: anglesToRulaWorksheet(), anglesToRebaWorksheet()
 *      convert CV-derived angles to worksheet inputs, documenting what was auto-
 *      detected vs assumed.
 *   3. Convenience wrappers: calcRULA(), calcREBA() chain both for backward compat.
 *
 * Sources:
 *   - McAtamney & Corlett (1993) — RULA original paper
 *   - Hignett & McAtamney (2000) — REBA original paper
 *   - Meat Institute RULA/REBA Documentation Tools
 *   - NC State Ergonomics Center Quick Reference Tables (2020)
 *
 * CV angle math: Pose2Sim/common.py points_to_angles(), fixed_angles();
 * BLAZEPOSE skeleton mapping from Pose2Sim/skeletons.py.
 *
 * Coordinate input: pass MediaPipe worldLandmarks with isWorld=true (the
 * validated path). Image landmarks with isWorld=false are a degraded fallback.
 */

export type Vec3 = [number, number, number];
export interface P2SLandmark { x: number; y: number; z: number; visibility?: number }

// ── vector helpers (verbatim from Pose2Sim port) ──
function v3(a: Vec3, b: Vec3): Vec3 { return [b[0] - a[0], b[1] - a[1], b[2] - a[2]]; }
function dot(a: Vec3, b: Vec3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function mg(v: Vec3): number { return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
function mp(a: Vec3, b: Vec3): Vec3 { return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]; }
function cross3(u: Vec3, v: Vec3): Vec3 {
  return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
}

// ── Pose2Sim-ported angle math (verbatim) ──
function p2s3(a: Vec3, b: Vec3, c: Vec3): number {
  const u = v3(b, a), v_ = v3(b, c);
  return Math.atan2(mg(cross3(u, v_)), dot(u, v_)) * 180 / Math.PI;
}
function p2s4(a: Vec3, b: Vec3, c: Vec3, d: Vec3): number {
  const u = v3(a, b), v_ = v3(c, d);
  return Math.atan2(mg(cross3(u, v_)), dot(u, v_)) * 180 / Math.PI;
}
function p2sFix(raw: number, offset: number, mult: number): number {
  let a = ((raw + offset) * mult + 180) % 360 - 180;
  return a < -180 ? a + 360 : a;
}

// ═══════════════════════════════════════════════════════════════════════════
// SECTION 1: TYPES
// ═══════════════════════════════════════════════════════════════════════════

/** Legacy task inputs — preserved for backward compatibility. */
export interface P2STaskInputs {
  load: number;              // 0=<2kg, 1=2-10kg, 2=>10kg (legacy mapping)
  freq: number;              // legacy: 1 if static/repeated, 0 otherwise
  grip: number;              // coupling: 0=good, 1=fair, 2=poor
  seatedSupport?: boolean;
  activity?: number;         // REBA activity 0-3

  // ── Explicit worksheet-level overrides (all optional, CV-safe defaults) ──
  wristTwist?: 1 | 2;              // RULA: 1=mid-range, 2=end-range (default 1)
  armSupported?: boolean;           // RULA: upper arm supported or leaning (-1)
  neckTwist?: boolean;              // RULA/REBA: neck twisted (+1)
  trunkTwist?: boolean;             // RULA/REBA: trunk twisted (+1)
  trunkSideBend?: boolean;          // RULA/REBA: trunk side bending (+1)
  forceLoadScore?: 0 | 1 | 2 | 3;  // RULA: direct force/load override
  shockForce?: boolean;             // RULA/REBA: shock/rapid buildup
  staticPosture?: boolean;          // held >1 min
  repeatedAction?: boolean;         // ≥4×/min

  // REBA-specific overrides
  couplingScore?: 0 | 1 | 2 | 3;   // REBA: good/fair/poor/unacceptable
  rebaForceScore?: number;          // REBA: direct force 0-3 override
  activityStatic?: boolean;         // REBA: static >1min (+1)
  activityRepeated?: boolean;       // REBA: repeated >4×/min (+1)
  activityRapidChange?: boolean;    // REBA: rapid large changes (+1)
}

/**
 * RULA Worksheet — every published variable from McAtamney & Corlett (1993).
 * Pure scoring input: no CV dependency. Every field is a direct worksheet value.
 */
export interface RulaWorksheet {
  upperArm: number;         // 1-6 (posture score with all modifiers applied)
  lowerArm: number;         // 1-3 (posture score with all modifiers applied)
  wrist: number;            // 1-4 (posture score with all modifiers applied)
  wristTwist: 1 | 2;        // 1=mid-range rotation, 2=at or near end of range
  neck: number;             // 1-6 (posture score with all modifiers applied)
  trunk: number;            // 1-6 (posture score with all modifiers applied)
  legs: 1 | 2;              // 1=legs/feet supported & balanced, 2=not
  muscleUse: 0 | 1;         // +1 if posture mainly static (>1min) or repeated (≥4×/min)
  forceLoad: 0 | 1 | 2 | 3; // 0=<2kg, 1=2-10kg intermittent, 2=2-10kg static/repeated, 3=>10kg or shock
}

/**
 * REBA Worksheet — every published variable from Hignett & McAtamney (2000).
 * Pure scoring input: no CV dependency.
 */
export interface RebaWorksheet {
  neck: number;             // 1-3 (posture score with modifiers)
  trunk: number;            // 1-5 (posture score with modifiers)
  legs: number;             // 1-4 (posture score with modifiers)
  upperArm: number;         // 1-6 (posture score with modifiers)
  lowerArm: 1 | 2;          // posture score
  wrist: number;            // 1-3 (posture score with modifiers)
  forceLoad: number;        // 0-3: 0=<5kg, 1=5-10kg, 2=>10kg, +1 shock/rapid
  coupling: number;         // 0-3: 0=good, 1=fair, 2=poor, 3=unacceptable
  activity: number;         // 0-3: sum of three independent +1 modifiers
}

export interface P2SAngles {
  tf: number; ts: number; trunkRot: number; nf: number; ns: number;
  ua: number; la: number; wr: number; kneeFlex: number;
  bilateral: boolean; shoulderRaised: boolean; armAbducted: boolean;
  laCross: boolean; wrBent: boolean;
  joints: {
    rElbow: number; lElbow: number; rShoulder: number; lShoulder: number;
    rWrist: number; lWrist: number; rKnee: number; lKnee: number;
  };
  isWorld: boolean;
  neckRelativeSigned?: number;
  neckVertical?: number;
  headPitchVertical?: number;
  headPitchRelative?: number;
  independentSides?: boolean;
  leftAbducted?: boolean; rightAbducted?: boolean;
  leftCross?: boolean; rightCross?: boolean;
}

export interface P2SRulaResult {
  ua: number; la: number; wr: number; nk: number; tr: number; lg: number;
  wristArmScore: number; neckTrunkLegScore: number;
  poseScoreA: number; poseScoreB: number; fs: number;
  /** The worksheet inputs that produced this score (for transparency/override UI). */
  worksheet?: RulaWorksheet;
}
export interface P2SRebaResult {
  nk: number; tr: number; lg: number; ua: number; la: number; wr: number;
  scoreA: number; scoreB: number; postureScoreA: number; postureScoreB: number; fs: number;
  /** The worksheet inputs that produced this score (for transparency/override UI). */
  worksheet?: RebaWorksheet;
}

// ═══════════════════════════════════════════════════════════════════════════
// SECTION 2: PUBLISHED LOOKUP TABLES
// ═══════════════════════════════════════════════════════════════════════════

/**
 * RULA Table A — McAtamney & Corlett (1993).
 * Full 4D table: [upperArm 1-6][lowerArm 1-3][wrist 1-4][wristTwist 1-2].
 * Verified against Meat Institute RULA Documentation Tool and NC State (2020).
 * Access: RULA_TABLE_A[ua-1][la-1][wr-1][twist-1]
 */
export const RULA_TABLE_A: number[][][][] = [
  // UA=1
  [
    [[1, 2], [2, 2], [2, 3], [3, 3]],  // LA=1, W=1..4
    [[2, 2], [2, 2], [3, 3], [3, 3]],  // LA=2
    [[2, 3], [3, 3], [3, 3], [4, 4]],  // LA=3
  ],
  // UA=2
  [
    [[2, 3], [3, 3], [3, 4], [4, 4]],
    [[3, 3], [3, 3], [3, 4], [4, 4]],
    [[3, 4], [4, 4], [4, 4], [5, 5]],
  ],
  // UA=3
  [
    [[3, 3], [4, 4], [4, 4], [5, 5]],
    [[3, 4], [4, 4], [4, 4], [5, 5]],
    [[4, 4], [4, 4], [4, 5], [5, 5]],
  ],
  // UA=4
  [
    [[4, 4], [4, 4], [4, 5], [5, 5]],
    [[4, 4], [4, 4], [4, 5], [5, 5]],
    [[4, 4], [4, 5], [5, 5], [6, 6]],
  ],
  // UA=5
  [
    [[5, 5], [5, 5], [5, 6], [6, 7]],
    [[5, 6], [6, 6], [6, 7], [7, 7]],
    [[6, 6], [6, 7], [7, 7], [7, 8]],
  ],
  // UA=6
  [
    [[7, 7], [7, 7], [7, 8], [8, 9]],
    [[8, 8], [8, 8], [8, 9], [9, 9]],
    [[9, 9], [9, 9], [9, 9], [9, 9]],
  ],
];

/**
 * RULA Table B — McAtamney & Corlett (1993).
 * 3D: [neck 1-6][trunk 1-6][legs 1-2].
 * Verified against Meat Institute and NC State (2020).
 * Access: RULA_TABLE_B[nk-1][tr-1][lg-1]
 */
export const RULA_TABLE_B: number[][][] = [
  [[1, 3], [2, 3], [3, 4], [5, 5], [6, 6], [7, 7]],  // Neck=1
  [[2, 3], [2, 3], [4, 5], [5, 5], [6, 7], [7, 7]],  // Neck=2
  [[3, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 7]],  // Neck=3
  [[5, 5], [5, 6], [6, 7], [7, 7], [7, 7], [8, 8]],  // Neck=4
  [[7, 7], [7, 7], [7, 8], [8, 8], [8, 8], [8, 8]],  // Neck=5
  [[8, 8], [8, 8], [8, 8], [8, 9], [9, 9], [9, 9]],  // Neck=6
];

/**
 * RULA Table C — McAtamney & Corlett (1993).
 * 2D: [wristArmScore 1-8][neckTrunkLegScore 1-7].
 * Access: RULA_TABLE_C[was-1][ntls-1]
 */
export const RULA_TABLE_C: number[][] = [
  [1, 2, 3, 3, 4, 5, 5],
  [2, 2, 3, 4, 4, 5, 5],
  [3, 3, 3, 4, 4, 5, 6],
  [3, 3, 3, 4, 5, 6, 6],
  [4, 4, 4, 5, 6, 7, 7],
  [4, 4, 5, 6, 6, 7, 7],
  [5, 5, 6, 6, 7, 7, 7],
  [5, 5, 6, 7, 7, 7, 7],
];

/**
 * REBA Table A — Hignett & McAtamney (2000).
 * 3D: [trunk 1-5][neck 1-3][legs 1-4].
 * Access: REBA_TABLE_A[tr-1][nk-1][lg-1]
 */
export const REBA_TABLE_A: number[][][] = [
  [[1, 2, 3, 4], [1, 2, 3, 4], [3, 3, 5, 6]],
  [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],
  [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],
  [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
  [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],
];

/**
 * REBA Table B — Hignett & McAtamney (2000).
 * 3D: [upperArm 1-6][lowerArm 1-2][wrist 1-3].
 * Access: REBA_TABLE_B[ua-1][la-1][wr-1]
 */
export const REBA_TABLE_B: number[][][] = [
  [[1, 2, 2], [1, 2, 3]],
  [[1, 2, 3], [2, 3, 4]],
  [[3, 4, 5], [4, 5, 5]],
  [[4, 5, 5], [5, 6, 7]],
  [[6, 7, 8], [7, 8, 8]],
  [[7, 8, 8], [8, 9, 9]],
];

/**
 * REBA Table C — Hignett & McAtamney (2000).
 * 2D: [scoreA 1-12][scoreB 1-12].
 * Fixed rows A=5,9,10,11 from original port errors.
 * Access: REBA_TABLE_C[sA-1][sB-1]
 */
export const REBA_TABLE_C: number[][] = [
  [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],        // A=1
  [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],        // A=2
  [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],        // A=3
  [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],        // A=4
  [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],        // A=5
  [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],    // A=6
  [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],   // A=7
  [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11], // A=8
  [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12], // A=9
  [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12], // A=10
  [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12], // A=11
  [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12], // A=12
];

// ═══════════════════════════════════════════════════════════════════════════
// SECTION 3: PURE WORKSHEET SCORING (no CV dependency)
// ═══════════════════════════════════════════════════════════════════════════

/** Clamp and 0-index for table lookup. */
function idx(val: number, min: number, max: number): number {
  return Math.min(Math.max(val, min), max) - min;
}

/**
 * Score RULA from worksheet-level inputs.
 * Pure function: table lookups only, no angle math.
 * McAtamney & Corlett (1993) exact methodology.
 */
export function scoreRula(ws: RulaWorksheet): P2SRulaResult {
  // Table A lookup: [ua][la][wr][twist]
  const poseScoreA = RULA_TABLE_A
    [idx(ws.upperArm, 1, 6)]
    [idx(ws.lowerArm, 1, 3)]
    [idx(ws.wrist, 1, 4)]
    [idx(ws.wristTwist, 1, 2)];

  const wristArmScore = Math.min(poseScoreA + ws.muscleUse + ws.forceLoad, 8);

  // Table B lookup: [neck][trunk][legs]
  const poseScoreB = RULA_TABLE_B
    [idx(ws.neck, 1, 6)]
    [idx(ws.trunk, 1, 6)]
    [idx(ws.legs, 1, 2)];

  const neckTrunkLegScore = Math.min(poseScoreB + ws.muscleUse + ws.forceLoad, 9);

  // Table C lookup: [wristArmScore][neckTrunkLegScore]
  const fs = RULA_TABLE_C
    [idx(wristArmScore, 1, 8)]
    [idx(neckTrunkLegScore, 1, 7)];

  return {
    ua: ws.upperArm,
    la: ws.lowerArm,
    wr: ws.wrist,
    nk: ws.neck,
    tr: ws.trunk,
    lg: ws.legs,
    wristArmScore,
    neckTrunkLegScore,
    poseScoreA,
    poseScoreB,
    fs,
    worksheet: ws,
  };
}

/**
 * Score REBA from worksheet-level inputs.
 * Pure function: table lookups only, no angle math.
 * Hignett & McAtamney (2000) exact methodology.
 */
export function scoreReba(ws: RebaWorksheet): P2SRebaResult {
  // Table A: [trunk][neck][legs] + force
  const postureScoreA = REBA_TABLE_A
    [idx(ws.trunk, 1, 5)]
    [idx(ws.neck, 1, 3)]
    [idx(ws.legs, 1, 4)];
  const scoreA = Math.min(postureScoreA + ws.forceLoad, 12);

  // Table B: [upperArm][lowerArm][wrist] + coupling
  const postureScoreB = REBA_TABLE_B
    [idx(ws.upperArm, 1, 6)]
    [idx(ws.lowerArm, 1, 2)]
    [idx(ws.wrist, 1, 3)];
  const scoreB = Math.min(postureScoreB + ws.coupling, 12);

  // Table C: [scoreA][scoreB] + activity
  const rebaScore = REBA_TABLE_C
    [idx(scoreA, 1, 12)]
    [idx(scoreB, 1, 12)];
  const fs = Math.min(rebaScore + ws.activity, 15);

  return {
    nk: ws.neck,
    tr: ws.trunk,
    lg: ws.legs,
    ua: ws.upperArm,
    la: ws.lowerArm,
    wr: ws.wrist,
    scoreA,
    scoreB,
    postureScoreA,
    postureScoreB,
    fs,
    worksheet: ws,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// SECTION 4: ANGLE-TO-WORKSHEET MAPPERS
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Map CV-derived angles + task inputs to a RULA worksheet.
 * Variables that cannot be determined from monocular video use the task
 * input override if provided, otherwise default to conservative assumptions.
 */
export function anglesToRulaWorksheet(ang: P2SAngles, ti: P2STaskInputs = { load: 0, freq: 1, grip: 0 }): RulaWorksheet {
  // Upper arm posture score
  let ua = ang.ua <= 20 ? 1 : ang.ua <= 45 ? 2 : ang.ua <= 90 ? 3 : 4;
  if (ang.shoulderRaised) ua++;
  if (ang.armAbducted) ua++;
  if (ti.armSupported) ua = Math.max(ua - 1, 1);

  // Lower arm posture score
  let la = (ang.la >= 60 && ang.la <= 100) ? 1 : 2;
  if (ang.laCross) la++;

  // Wrist posture score
  let wr = ang.wr <= 0 ? 1 : ang.wr <= 15 ? 2 : 3;
  if (ang.wrBent) wr = Math.min(wr + 1, 4);

  // Wrist twist: cannot be determined from monocular video (pronation/supination).
  // Default to 1 (mid-range) unless explicitly overridden.
  const wristTwist: 1 | 2 = ti.wristTwist ?? 1;

  // Neck posture score
  let nk = ang.neckRelativeSigned !== undefined
    ? (ang.neckRelativeSigned < -2 ? 4 : ang.nf <= 10 ? 1 : ang.nf <= 20 ? 2 : 3)
    : (ang.nf <= 10 ? 1 : ang.nf <= 20 ? 2 : ang.nf <= 30 ? 3 : 4);
  // Neck twist: separate from side bend. Cannot be reliably measured from monocular video.
  // ns measures side bend (ear tilt), not axial rotation (twist).
  if (ti.neckTwist) nk++;
  // Neck side bend (can be detected from CV via ear positions)
  if (ang.ns > 15) nk++;

  // Trunk posture score
  let tr = ang.tf <= 0 ? 1 : ang.tf <= 20 ? 2 : ang.tf <= 60 ? 3 : 4;
  // Trunk twist: use explicit override if provided, else fall back to CV rotation estimate
  if (ti.trunkTwist ?? ang.trunkRot > 20) tr++;
  // Trunk side bend: use explicit override if provided, else fall back to CV shoulder tilt
  if (ti.trunkSideBend ?? ang.ts > 10) tr++;

  // Legs
  const lg: 1 | 2 = (ti.seatedSupport || ang.bilateral) ? 1 : 2;

  // Muscle use: +1 if posture mainly static (held >1 min) or repeated ≥4×/min
  let muscleUse: 0 | 1;
  if (ti.staticPosture !== undefined || ti.repeatedAction !== undefined) {
    muscleUse = (ti.staticPosture || ti.repeatedAction) ? 1 : 0;
  } else {
    muscleUse = ti.freq >= 1 ? 1 : 0;
  }

  // Force/load score: 4 published levels
  let forceLoad: 0 | 1 | 2 | 3;
  if (ti.forceLoadScore !== undefined) {
    forceLoad = ti.forceLoadScore;
  } else if (ti.shockForce) {
    forceLoad = 3;
  } else {
    // Legacy mapping: load 0=<2kg→+0, 1=2-10kg→+1 (intermittent assumed), 2=>10kg→+3
    forceLoad = ti.load === 0 ? 0 : ti.load === 1 ? 1 : 3;
  }

  return { upperArm: ua, lowerArm: la, wrist: wr, wristTwist, neck: nk, trunk: tr, legs: lg, muscleUse, forceLoad };
}

/**
 * Map CV-derived angles + task inputs to a REBA worksheet.
 * Variables that cannot be determined from monocular video use the task
 * input override if provided, otherwise default to conservative assumptions.
 */
export function anglesToRebaWorksheet(ang: P2SAngles, ti: P2STaskInputs = { load: 0, freq: 1, grip: 0 }): RebaWorksheet {
  // Neck — REBA: "+1 if twisted or side flexed" (single OR condition, Hignett & McAtamney 2000 Fig. 1)
  let nk = (ang.neckRelativeSigned !== undefined && ang.neckRelativeSigned < -2) || ang.nf > 20 ? 2 : 1;
  if (ti.neckTwist || ang.ns > 15) nk++;

  // Trunk — REBA: "+1 if twisted or side flexed" (single OR condition, Hignett & McAtamney 2000 Fig. 1)
  let tr = ang.tf <= 5 ? 1 : ang.tf <= 20 ? 2 : ang.tf <= 60 ? 3 : 4;
  if ((ti.trunkTwist ?? ang.trunkRot > 20) || (ti.trunkSideBend ?? ang.ts > 10)) tr++;

  // Legs
  let lg = (ti.seatedSupport || ang.bilateral) ? 1 : 2;
  if (!ti.seatedSupport) {
    if (ang.kneeFlex > 30 && ang.kneeFlex <= 60) lg++;
    else if (ang.kneeFlex > 60) lg += 2;
  }

  // Upper arm
  let ua = ang.ua <= 20 ? 1 : ang.ua <= 45 ? 2 : ang.ua <= 90 ? 3 : 4;
  if (ang.shoulderRaised) ua++;
  if (ang.armAbducted) ua++;
  // Note: REBA also has -1 for arm supported or leaning, same as RULA
  if (ti.armSupported) ua = Math.max(ua - 1, 1);

  // Lower arm
  const la: 1 | 2 = (ang.la >= 60 && ang.la <= 100) ? 1 : 2;

  // Wrist
  let wr = ang.wr <= 15 ? 1 : 2;
  if (ang.wrBent) wr = Math.min(wr + 1, 3);

  // Force/load: REBA uses 0/+1/+2 for weight bands, +1 for shock
  let forceLoad: number;
  if (ti.rebaForceScore !== undefined) {
    forceLoad = ti.rebaForceScore;
  } else {
    forceLoad = ti.load;
    if (ti.shockForce) forceLoad = Math.min(forceLoad + 1, 3);
  }

  // Coupling: 0=good, 1=fair, 2=poor, 3=unacceptable
  const coupling: number = ti.couplingScore ?? ti.grip;

  // Activity: 0-3 (three independent +1 modifiers)
  let activity: number;
  if (ti.activityStatic !== undefined || ti.activityRepeated !== undefined || ti.activityRapidChange !== undefined) {
    activity = (ti.activityStatic ? 1 : 0) + (ti.activityRepeated ? 1 : 0) + (ti.activityRapidChange ? 1 : 0);
  } else if (ti.activity !== undefined) {
    activity = ti.activity;
  } else {
    activity = ti.freq >= 1 ? 1 : 0;
  }

  return { neck: nk, trunk: tr, legs: lg, upperArm: ua, lowerArm: la, wrist: wr, forceLoad, coupling, activity };
}

// ═══════════════════════════════════════════════════════════════════════════
// SECTION 5: CONVENIENCE WRAPPERS (backward compatible)
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Calculate RULA score from CV angles and task inputs.
 * Chains: angles → worksheet → pure scoring.
 * Backward compatible with original calcRULA signature.
 */
export function calcRULA(ang: P2SAngles, ti: P2STaskInputs = { load: 0, freq: 1, grip: 0 }): P2SRulaResult {
  const ws = anglesToRulaWorksheet(ang, ti);
  return scoreRula(ws);
}

/**
 * Calculate REBA score from CV angles and task inputs.
 * Chains: angles → worksheet → pure scoring.
 * Backward compatible with original calcREBA signature.
 */
export function calcREBA(ang: P2SAngles, ti: P2STaskInputs = { load: 0, freq: 1, grip: 0 }): P2SRebaResult {
  const ws = anglesToRebaWorksheet(ang, ti);
  return scoreReba(ws);
}

// ═══════════════════════════════════════════════════════════════════════════
// SECTION 6: CV ANGLE EXTRACTION (preserved verbatim)
// ═══════════════════════════════════════════════════════════════════════════

/** Verbatim port of calcAngles(l, isWorld). */
export function calcAngles(l: P2SLandmark[], isWorld: boolean): P2SAngles {
  const p = (i: number): Vec3 => [l[i].x, l[i].y, l[i].z];

  const RShoulder = p(12), LShoulder = p(11);
  const RElbow = p(14), LElbow = p(13);
  const RWrist = p(16), LWrist = p(15);
  const RHip = p(24), LHip = p(23);
  const RKnee = p(26), LKnee = p(25);
  const RAnkle = p(28), LAnkle = p(27);
  const RIndex = p(20), LIndex = p(19);
  const LEar = p(7), REar = p(8);

  const Hip = mp(LHip, RHip);
  const Neck = mp(LShoulder, RShoulder);
  const Head = mp(LEar, REar);

  const rElbow = p2sFix(p2s3(RWrist, RElbow, RShoulder), 180, -1);
  const lElbow = p2sFix(p2s3(LWrist, LElbow, LShoulder), 180, -1);
  const la = (Math.abs(rElbow) + Math.abs(lElbow)) / 2;

  const rShoulder = p2sFix(p2s4(RElbow, RShoulder, Hip, Neck), 0, -1);
  const lShoulder = p2sFix(p2s4(LElbow, LShoulder, Hip, Neck), 0, -1);
  const ua = Math.max(Math.abs(rShoulder), Math.abs(lShoulder));

  // Wrist flexion: angle at the WRIST joint (vertex = wrist), between forearm
  // (wrist->elbow) and hand (wrist->index). Both sides must use the wrist as the
  // vertex. The left previously used LIndex as the vertex (measuring an angle at
  // the finger, not the wrist), so identical left/right arm positions produced
  // different numbers. Fixed to mirror the right side.
  const rWrist = p2sFix(p2s3(RElbow, RWrist, RIndex), -180, 1);
  const lWrist = p2sFix(p2s3(LElbow, LWrist, LIndex), -180, 1);
  const wr = Math.max(Math.abs(rWrist), Math.abs(lWrist));

  const rKnee = p2sFix(p2s3(RAnkle, RKnee, RHip), -180, 1);
  const lKnee = p2sFix(p2s3(LAnkle, LKnee, LHip), -180, 1);
  const kneeFlex = Math.max(Math.abs(rKnee), Math.abs(lKnee));

  const trunkSeg = p2sFix(Math.atan2(
    isWorld ? (Neck[1] - Hip[1]) : (Hip[1] - Neck[1]),
    Math.sqrt(Math.pow(Neck[0] - Hip[0], 2) + Math.pow(Neck[2] - Hip[2], 2) + 1e-9),
  ) * 180 / Math.PI, 0, 1);
  const tf = Math.max(0, 90 - Math.abs(trunkSeg));

  const ts = isWorld
    ? Math.abs(Math.atan2(LShoulder[1] - RShoulder[1], Math.abs(LShoulder[0] - RShoulder[0]) + 1e-9) * 180 / Math.PI)
    : Math.abs(Math.atan2(Math.abs(LShoulder[1] - RShoulder[1]), Math.abs(LShoulder[0] - RShoulder[0]) + 1e-9) * 180 / Math.PI);

  const trunkRot = isWorld
    ? Math.abs(Math.atan2(Math.abs(LShoulder[2] - RShoulder[2]), Math.abs(LShoulder[0] - RShoulder[0]) + 1e-9) * 180 / Math.PI)
    : 0;

  const neckVec = v3(Neck, Head);
  const vert: Vec3 = isWorld ? [0, 1, 0] : [0, -1, 0];
  const nfRaw = Math.acos(Math.max(-1, Math.min(1, dot(neckVec, vert) / (mg(neckVec) * mg(vert) + 1e-9)))) * 180 / Math.PI;
  const nf = nfRaw;

  const ns = Math.abs(Math.atan2(Math.abs(LEar[1] - REar[1]), Math.abs(LEar[0] - REar[0]) + 1e-9) * 180 / Math.PI);

  const shoulderRaised = isWorld
    ? (RElbow[1] > RShoulder[1] + 0.02) || (LElbow[1] > LShoulder[1] + 0.02)
    : (RElbow[1] < RShoulder[1] - 0.02) || (LElbow[1] < LShoulder[1] - 0.02);

  const armAbducted =
    Math.abs(RElbow[0] - RShoulder[0]) > 0.08 ||
    Math.abs(LElbow[0] - LShoulder[0]) > 0.08;

  const laCross =
    Math.abs(RWrist[0] - RShoulder[0]) > 0.15 ||
    Math.abs(LWrist[0] - LShoulder[0]) > 0.15;

  const wrBent = wr > 15;

  const bilateral = Math.abs(RAnkle[1] - LAnkle[1]) < (isWorld ? 0.06 : 0.05);

  return {
    tf, ts, trunkRot, nf, ns, ua, la, wr, kneeFlex,
    bilateral, shoulderRaised, armAbducted, laCross, wrBent,
    joints: { rElbow, lElbow, rShoulder, lShoulder, rWrist, lWrist, rKnee, lKnee },
    isWorld,
  };
}

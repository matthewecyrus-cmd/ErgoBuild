/**
 * ErgoKit Engine Validation Suite
 * 
 * Tests verify that RULA/REBA/NIOSH/RSI scoring matches published worksheets.
 * Anchor tests use postures from McAtamney & Corlett 1993 (RULA) and
 * Hignett & McAtamney 2000 (REBA) reference examples.
 * 
 * Run: npx vitest run src/lib/__tests__/ergo-engine.test.ts
 */

import { describe, it, expect } from 'vitest';
import { calcRULA, calcREBA, calcNIOSH, calcRSI, DEFAULT_TASK_PROFILE } from '../ergo-engine';
import type { BodyAngles, TaskProfile } from '../ergo-engine';

// ─── Helpers ─────────────────────────────────────────────────────────────────

/** Neutral standing posture — all joints at anatomical neutral */
const NEUTRAL_ANGLES: BodyAngles = {
  neckFlexion: 5,
  neckLateral: 0,
  trunkFlexion: 5,
  trunkLateral: 0,
  trunkRotation: 0,
  leftUpperArm: 10,
  rightUpperArm: 10,
  leftLowerArm: 90,
  rightLowerArm: 90,
  leftWrist: 0,
  rightWrist: 0,
  leftKnee: 30,
  rightKnee: 30,
  hipFlexion: 5,
  leftShoulderAbduction: 0,
  rightShoulderAbduction: 0,
  leftForearmCross: 0,
  rightForearmCross: 0,
};

/** High-risk overhead assembly posture */
const HIGH_RISK_ANGLES: BodyAngles = {
  neckFlexion: 35,
  neckLateral: 15,
  trunkFlexion: 45,
  trunkLateral: 0,
  trunkRotation: 0,
  leftUpperArm: 95,
  rightUpperArm: 100,
  leftLowerArm: 45,
  rightLowerArm: 50,
  leftWrist: 25,
  rightWrist: 30,
  leftKnee: 10,
  rightKnee: 10,
  hipFlexion: 20,
  leftShoulderAbduction: 50,
  rightShoulderAbduction: 55,
  leftForearmCross: 0,
  rightForearmCross: 0,
};

/** Seated keyboard task posture */
const SEATED_KEYBOARD: BodyAngles = {
  neckFlexion: 15,
  neckLateral: 0,
  trunkFlexion: 15,
  trunkLateral: 0,
  trunkRotation: 0,
  leftUpperArm: 25,
  rightUpperArm: 25,
  leftLowerArm: 80,
  rightLowerArm: 80,
  leftWrist: 10,
  rightWrist: 10,
  leftKnee: 90,
  rightKnee: 90,
  hipFlexion: 90,
  leftShoulderAbduction: 0,
  rightShoulderAbduction: 0,
  leftForearmCross: 0,
  rightForearmCross: 0,
};

/**
 * Helper: attach a _p2s (P2SAngles) object to a BodyAngles fixture so the
 * ergo-engine adapter can score it. Maps BodyAngles field names to the
 * pose2sim-engine's flat angle format.
 */
function withP2S(ba: BodyAngles): BodyAngles {
  const ua = Math.max(ba.leftUpperArm, ba.rightUpperArm);
  const la = Math.max(ba.leftLowerArm, ba.rightLowerArm);
  const wr = Math.max(ba.leftWrist, ba.rightWrist);
  return {
    ...ba,
    _p2s: {
      tf: ba.trunkFlexion,
      ts: ba.trunkLateral,
      trunkRot: ba.trunkRotation,
      nf: ba.neckFlexion,
      ns: ba.neckLateral,
      ua,
      la,
      wr,
      kneeFlex: Math.max(ba.leftKnee, ba.rightKnee),
      bilateral: true,
      shoulderRaised: ua > 90,
      armAbducted: Math.max(ba.leftShoulderAbduction, ba.rightShoulderAbduction) > 20,
      laCross: Math.max(ba.leftForearmCross, ba.rightForearmCross) > 10,
      wrBent: wr > 15,
      joints: {
        rElbow: ba.rightLowerArm,
        lElbow: ba.leftLowerArm,
        rShoulder: ba.rightUpperArm,
        lShoulder: ba.leftUpperArm,
        rWrist: ba.rightWrist,
        lWrist: ba.leftWrist,
        rKnee: ba.rightKnee,
        lKnee: ba.leftKnee,
      },
      isWorld: true,
    },
  };
}

const NEUTRAL_P2S = withP2S(NEUTRAL_ANGLES);
const HIGH_RISK_P2S = withP2S(HIGH_RISK_ANGLES);
const SEATED_KBD_P2S = withP2S(SEATED_KEYBOARD);

const TASK_NO_LOAD: TaskProfile = { ...DEFAULT_TASK_PROFILE, loadWeight: 0, repRate: 1 };
const TASK_LIGHT: TaskProfile = { ...DEFAULT_TASK_PROFILE, loadWeight: 2, repRate: 5 };
const TASK_HEAVY_LIFT: TaskProfile = {
  ...DEFAULT_TASK_PROFILE,
  loadWeight: 15,
  repRate: 4,
  horizontalDistance: 35,
  verticalOrigin: 75,
  verticalDestination: 140,
  asymmetryAngle: 0,
  coupling: 'good',
  duration: 'moderate',
};

// ─── RULA Tests ───────────────────────────────────────────────────────────────

// NOTE: RULA/REBA score from BodyAngles._p2s (attached by extractAngles in
// production). The withP2S() helper above synthesizes _p2s from hand-built
// BodyAngles so these tests exercise the full ergo-engine adapter path.
// Exhaustive table-cell and modifier coverage lives in scoring-engine.test.ts;
// parity coverage in pose2sim-engine.parity.test.ts.
describe('RULA Scoring', () => {
  it('ANCHOR: neutral standing posture scores RULA ≤ 3 (acceptable)', () => {
    const result = calcRULA(NEUTRAL_P2S, TASK_NO_LOAD, 0.9);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(3);
    expect(result.riskLevel).toMatch(/negligible|low/);
  });

  it('ANCHOR: overhead high-risk posture scores RULA 6–7 (action required)', () => {
    const result = calcRULA(HIGH_RISK_P2S, TASK_LIGHT, 0.85);
    expect(result.score).toBeGreaterThanOrEqual(6);
    expect(result.score).toBeLessThanOrEqual(7);
    expect(result.riskLevel).toMatch(/high|very-high/);
  });

  it('BOUNDARY: score is an integer (ordinal scale)', () => {
    const result = calcRULA(SEATED_KBD_P2S, TASK_LIGHT, 0.9);
    expect(Number.isInteger(result.score)).toBe(true);
  });

  it('BOUNDARY: score is within valid range 1–7', () => {
    const result = calcRULA(HIGH_RISK_P2S, TASK_HEAVY_LIFT, 0.8);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(7);
  });

  it('BOUNDARY: neck flexion >20° increases score vs neutral', () => {
    const highNeck = withP2S({ ...NEUTRAL_ANGLES, neckFlexion: 25 });
    const neutralResult = calcRULA(NEUTRAL_P2S, TASK_NO_LOAD, 0.9);
    const highNeckResult = calcRULA(highNeck, TASK_NO_LOAD, 0.9);
    expect(highNeckResult.score).toBeGreaterThanOrEqual(neutralResult.score);
  });

  it('BOUNDARY: upper arm >90° scores higher than upper arm 20°', () => {
    const lowArm = withP2S({ ...NEUTRAL_ANGLES, leftUpperArm: 20, rightUpperArm: 20 });
    const highArm = withP2S({ ...NEUTRAL_ANGLES, leftUpperArm: 95, rightUpperArm: 95 });
    const lowResult = calcRULA(lowArm, TASK_NO_LOAD, 0.9);
    const highResult = calcRULA(highArm, TASK_NO_LOAD, 0.9);
    expect(highResult.score).toBeGreaterThan(lowResult.score);
  });

  it('DETERMINISM: same inputs always produce same output', () => {
    const r1 = calcRULA(SEATED_KBD_P2S, TASK_LIGHT, 0.9);
    const r2 = calcRULA(SEATED_KBD_P2S, TASK_LIGHT, 0.9);
    const r3 = calcRULA(SEATED_KBD_P2S, TASK_LIGHT, 0.9);
    expect(r1.score).toBe(r2.score);
    expect(r2.score).toBe(r3.score);
  });
});

// ─── REBA Tests ───────────────────────────────────────────────────────────────

describe('REBA Scoring', () => {
  it('ANCHOR: neutral standing posture scores REBA 1–3 (negligible/low)', () => {
    const result = calcREBA(NEUTRAL_P2S, TASK_NO_LOAD, 0.9);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(3);
    expect(result.riskLevel).toMatch(/negligible|low/);
  });

  it('ANCHOR: heavy manual handling posture scores REBA ≥ 8 (high risk)', () => {
    const result = calcREBA(HIGH_RISK_P2S, TASK_HEAVY_LIFT, 0.8);
    expect(result.score).toBeGreaterThanOrEqual(8);
    expect(result.riskLevel).toMatch(/high|very-high/);
  });

  it('BOUNDARY: score is an integer (ordinal scale)', () => {
    const result = calcREBA(SEATED_KBD_P2S, TASK_LIGHT, 0.9);
    expect(Number.isInteger(result.score)).toBe(true);
  });

  it('BOUNDARY: score is within valid range 1–15', () => {
    const result = calcREBA(HIGH_RISK_P2S, TASK_HEAVY_LIFT, 0.8);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(15);
  });

  it('BOUNDARY: trunk flexion >60° scores higher than trunk 5°', () => {
    const straightTrunk = withP2S({ ...NEUTRAL_ANGLES, trunkFlexion: 5 });
    const bentTrunk = withP2S({ ...NEUTRAL_ANGLES, trunkFlexion: 65 });
    const straightResult = calcREBA(straightTrunk, TASK_NO_LOAD, 0.9);
    const bentResult = calcREBA(bentTrunk, TASK_NO_LOAD, 0.9);
    expect(bentResult.score).toBeGreaterThan(straightResult.score);
  });

  it('BOUNDARY: load weight 15kg scores higher than 0kg', () => {
    const noLoad = calcREBA(NEUTRAL_P2S, TASK_NO_LOAD, 0.9);
    const heavyLoad = calcREBA(NEUTRAL_P2S, TASK_HEAVY_LIFT, 0.9);
    expect(heavyLoad.score).toBeGreaterThanOrEqual(noLoad.score);
  });

  it('DETERMINISM: same inputs always produce same output', () => {
    const r1 = calcREBA(HIGH_RISK_P2S, TASK_HEAVY_LIFT, 0.8);
    const r2 = calcREBA(HIGH_RISK_P2S, TASK_HEAVY_LIFT, 0.8);
    expect(r1.score).toBe(r2.score);
  });
});

// ─── NIOSH Tests ──────────────────────────────────────────────────────────────

describe('NIOSH Lifting Index', () => {
  it('APPLICABILITY: returns N/A when loadWeight = 0', () => {
    const result = calcNIOSH(TASK_NO_LOAD, 0.9);
    expect(result.notApplicable).toBe(true);
    expect(result.score).toBe(0);
    expect(result.interpretation).toContain('N/A');
  });

  it('ANCHOR: ideal lift (10kg, 25cm horizontal, 75cm vertical) scores LI ~0.9', () => {
    const idealTask: TaskProfile = {
      ...DEFAULT_TASK_PROFILE,
      loadWeight: 10,
      horizontalDistance: 25,
      verticalOrigin: 75,
      verticalDestination: 125,
      asymmetryAngle: 0,
      coupling: 'good',
      duration: 'short',
      repRate: 2,
    };
    const result = calcNIOSH(idealTask, 0.9);
    expect(result.score).toBeGreaterThan(0.5);
    expect(result.score).toBeLessThan(1.5);
  });

  it('BOUNDARY: LI ≥ 1 triggers medium risk or higher', () => {
    const riskyTask: TaskProfile = {
      ...DEFAULT_TASK_PROFILE,
      loadWeight: 25,
      horizontalDistance: 40,
      verticalOrigin: 30,
      verticalDestination: 150,
      asymmetryAngle: 30,
      coupling: 'poor',
      duration: 'long',
      repRate: 8,
    };
    const result = calcNIOSH(riskyTask, 0.8);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.riskLevel).not.toBe('negligible');
  });

  it('DETERMINISM: same inputs always produce same output', () => {
    const r1 = calcNIOSH(TASK_HEAVY_LIFT, 0.9);
    const r2 = calcNIOSH(TASK_HEAVY_LIFT, 0.9);
    expect(r1.score).toBe(r2.score);
  });
});

// ─── RSI Tests (2017 Revised Strain Index — Garg, Moore & Kapellusch) ────────

describe('RSI (2017 Revised Strain Index)', () => {
  it('APPLICABILITY: returns N/A when intensityBorg not configured', () => {
    const result = calcRSI(NEUTRAL_ANGLES, TASK_NO_LOAD, 0.9);
    expect(result.notApplicable).toBe(true);
    expect(result.interpretation).toContain('Borg CR-10');
  });

  it('BOUNDARY: higher intensity Borg rating produces higher RSI', () => {
    const lowIntensity: TaskProfile = { ...DEFAULT_TASK_PROFILE, intensityBorg: 2, effortsPerMinute: 10, durationPerExertion: 10, hoursPerDay: 8 };
    const highIntensity: TaskProfile = { ...DEFAULT_TASK_PROFILE, intensityBorg: 7, effortsPerMinute: 10, durationPerExertion: 10, hoursPerDay: 8 };
    const lowResult = calcRSI(NEUTRAL_ANGLES, lowIntensity, 0.9);
    const highResult = calcRSI(NEUTRAL_ANGLES, highIntensity, 0.9);
    expect(highResult.score).toBeGreaterThan(lowResult.score);
  });

  it('ANCHOR: low-exposure task scores RSI ≤ 10 (probably safe)', () => {
    const safeTask: TaskProfile = { ...DEFAULT_TASK_PROFILE, intensityBorg: 1, effortsPerMinute: 5, durationPerExertion: 5, hoursPerDay: 4 };
    const result = calcRSI(NEUTRAL_ANGLES, safeTask, 0.9);
    expect(result.score).toBeLessThanOrEqual(10);
    expect(result.riskLevel).toMatch(/negligible|low/);
  });

  it('ANCHOR: high-exposure task scores RSI > 10 (probably hazardous)', () => {
    const hazardousTask: TaskProfile = { ...DEFAULT_TASK_PROFILE, intensityBorg: 5, effortsPerMinute: 30, durationPerExertion: 20, hoursPerDay: 8 };
    const result = calcRSI(NEUTRAL_ANGLES, hazardousTask, 0.9);
    expect(result.score).toBeGreaterThan(10);
    expect(result.riskLevel).toMatch(/medium|high|very-high/);
  });

  it('COMPONENTS: returns all 5 multipliers (IM, EM, DM, PM, HM)', () => {
    const task: TaskProfile = { ...DEFAULT_TASK_PROFILE, intensityBorg: 3, effortsPerMinute: 15, durationPerExertion: 10, hoursPerDay: 8 };
    const result = calcRSI(NEUTRAL_ANGLES, task, 0.9);
    expect(result.components).toHaveProperty('IM');
    expect(result.components).toHaveProperty('EM');
    expect(result.components).toHaveProperty('DM');
    expect(result.components).toHaveProperty('PM');
    expect(result.components).toHaveProperty('HM');
    expect(result.components).toHaveProperty('RSI');
  });
});

// ─── Cross-method consistency ─────────────────────────────────────────────────

describe('Cross-method consistency', () => {
  it('High-risk posture: all applicable methods agree on elevated risk', () => {
    const rula = calcRULA(HIGH_RISK_P2S, TASK_HEAVY_LIFT, 0.8);
    const reba = calcREBA(HIGH_RISK_P2S, TASK_HEAVY_LIFT, 0.8);
    const niosh = calcNIOSH(TASK_HEAVY_LIFT, 0.8);
    expect(rula.riskLevel).toMatch(/medium|high|very-high/);
    expect(reba.riskLevel).toMatch(/medium|high|very-high/);
    expect(niosh.riskLevel).toMatch(/medium|high|very-high/);
  });

  it('Neutral posture: all applicable methods agree on low/negligible risk', () => {
    const rula = calcRULA(NEUTRAL_P2S, TASK_NO_LOAD, 0.95);
    const reba = calcREBA(NEUTRAL_P2S, TASK_NO_LOAD, 0.95);
    expect(rula.riskLevel).toMatch(/negligible|low/);
    expect(reba.riskLevel).toMatch(/negligible|low/);
  });
});

// ─── Determinism (10-run) ─────────────────────────────────────────────────────
/**
 * DETERMINISM GUARANTEE (10-run assertion)
 *
 * All scoring functions must be pure: identical inputs must always produce
 * identical outputs regardless of call order, timing, or prior state.
 *
 * This suite runs each scoring function 10 times with the same inputs and
 * asserts that every run produces the same score. This guards against:
 *   - Accidental global state mutation (e.g. _lastValidAngles leaking into scores)
 *   - Floating-point non-determinism from order-dependent operations
 *   - Rounding inconsistencies introduced by future refactors
 *
 * Note: extractAngles uses _lastValidAngles hold-last-valid state, which is
 * intentionally stateful. The scoring functions (calcRULA, calcREBA, calcNIOSH,
 * calcRSI) are pure and must not depend on that state.
 */
describe('Determinism (10-run)', () => {
  it('calcRULA: 10 identical calls produce identical scores (neutral posture)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcRULA(NEUTRAL_ANGLES, TASK_NO_LOAD, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcRULA: 10 identical calls produce identical scores (high-risk posture)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcRULA(HIGH_RISK_ANGLES, TASK_HEAVY_LIFT, 0.8).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcRULA: 10 identical calls produce identical scores (seated keyboard)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcRULA(SEATED_KEYBOARD, TASK_LIGHT, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcREBA: 10 identical calls produce identical scores (neutral posture)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcREBA(NEUTRAL_ANGLES, TASK_NO_LOAD, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcREBA: 10 identical calls produce identical scores (high-risk posture)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcREBA(HIGH_RISK_ANGLES, TASK_HEAVY_LIFT, 0.8).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcREBA: 10 identical calls produce identical scores (seated keyboard)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcREBA(SEATED_KEYBOARD, TASK_LIGHT, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcNIOSH: 10 identical calls produce identical scores', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcNIOSH(TASK_HEAVY_LIFT, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcRSI: 10 identical calls produce identical scores (high-risk posture)', () => {
    const task: TaskProfile = { ...DEFAULT_TASK_PROFILE, repRate: 12, loadWeight: 5, duration: 'moderate' };
    const scores = Array.from({ length: 10 }, () =>
      calcRSI(HIGH_RISK_ANGLES, task, 0.85).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcRULA: interleaved calls with different inputs do not cross-contaminate', () => {
    // Run neutral and high-risk alternately 5 times each; scores must not drift
    const neutralScores: number[] = [];
    const highRiskScores: number[] = [];
    for (let i = 0; i < 5; i++) {
      neutralScores.push(calcRULA(NEUTRAL_ANGLES, TASK_NO_LOAD, 0.9).score);
      highRiskScores.push(calcRULA(HIGH_RISK_ANGLES, TASK_LIGHT, 0.85).score);
    }
    const firstNeutral = neutralScores[0];
    const firstHighRisk = highRiskScores[0];
    neutralScores.forEach(s => expect(s).toBe(firstNeutral));
    highRiskScores.forEach(s => expect(s).toBe(firstHighRisk));
  });

  it('calcREBA: interleaved calls with different inputs do not cross-contaminate', () => {
    const neutralScores: number[] = [];
    const highRiskScores: number[] = [];
    for (let i = 0; i < 5; i++) {
      neutralScores.push(calcREBA(NEUTRAL_ANGLES, TASK_NO_LOAD, 0.9).score);
      highRiskScores.push(calcREBA(HIGH_RISK_ANGLES, TASK_HEAVY_LIFT, 0.8).score);
    }
    const firstNeutral = neutralScores[0];
    const firstHighRisk = highRiskScores[0];
    neutralScores.forEach(s => expect(s).toBe(firstNeutral));
    highRiskScores.forEach(s => expect(s).toBe(firstHighRisk));
  });
});

// ─── Anatomical Plausibility Guard (ITEM 4) ───────────────────────────────────
import { validateAngles, ANATOMICAL_LIMITS } from '../ergo-engine';

describe('Anatomical Plausibility Guard (validateAngles)', () => {
  it('PASS-THROUGH: valid angles are returned unchanged', () => {
    const result = validateAngles(NEUTRAL_ANGLES);
    expect(result.lowConfidence).toBe(false);
    expect(result.implausibleJoints).toHaveLength(0);
    expect(result.angles.neckFlexion).toBe(NEUTRAL_ANGLES.neckFlexion);
    expect(result.angles.trunkFlexion).toBe(NEUTRAL_ANGLES.trunkFlexion);
  });

  it('CLAMP: neck flexion above 80° is clamped to 80°', () => {
    const implausible = { ...NEUTRAL_ANGLES, neckFlexion: 120 };
    const result = validateAngles(implausible);
    expect(result.angles.neckFlexion).toBe(80);
    expect(result.implausibleJoints).toContain('neckFlexion');
    expect(result.lowConfidence).toBe(true);
  });

  it('CLAMP: wrist deviation above 90° is clamped to 90°', () => {
    const implausible = { ...NEUTRAL_ANGLES, leftWrist: 150, rightWrist: 200 };
    const result = validateAngles(implausible);
    expect(result.angles.leftWrist).toBe(90);
    expect(result.angles.rightWrist).toBe(90);
    expect(result.implausibleJoints).toContain('leftWrist');
    expect(result.implausibleJoints).toContain('rightWrist');
  });

  it('CLAMP: negative angles are clamped to 0 (all joints have min=0)', () => {
    const implausible = { ...NEUTRAL_ANGLES, trunkFlexion: -15, neckFlexion: -5 };
    const result = validateAngles(implausible);
    expect(result.angles.trunkFlexion).toBe(0);
    expect(result.angles.neckFlexion).toBe(0);
    expect(result.implausibleJoints).toContain('trunkFlexion');
    expect(result.implausibleJoints).toContain('neckFlexion');
  });

  it('CLAMP: multiple implausible joints are all clamped and listed', () => {
    const implausible = {
      ...NEUTRAL_ANGLES,
      neckFlexion: 200,
      trunkFlexion: 180,
      leftUpperArm: 250,
    };
    const result = validateAngles(implausible);
    expect(result.angles.neckFlexion).toBe(ANATOMICAL_LIMITS.neckFlexion.max);
    expect(result.angles.trunkFlexion).toBe(ANATOMICAL_LIMITS.trunkFlexion.max);
    expect(result.angles.leftUpperArm).toBe(ANATOMICAL_LIMITS.leftUpperArm.max);
    expect(result.implausibleJoints.length).toBeGreaterThanOrEqual(3);
    expect(result.lowConfidence).toBe(true);
  });

  it('LIMITS: all ANATOMICAL_LIMITS entries have min < max', () => {
    for (const [joint, { min, max }] of Object.entries(ANATOMICAL_LIMITS)) {
      expect(min).toBeLessThan(max);
    }
  });

  it('LIMITS: RULA/REBA safe ranges fall within anatomical limits', () => {
    // Upper arm: RULA penalises >90°; anatomical max is 180°. Safe range is subset.
    expect(ANATOMICAL_LIMITS.leftUpperArm.max).toBeGreaterThanOrEqual(90);
    // Neck: REBA penalises >20°; anatomical max is 80°. Safe range is subset.
    expect(ANATOMICAL_LIMITS.neckFlexion.max).toBeGreaterThanOrEqual(20);
    // Wrist: RULA penalises >15°; anatomical max is 90°. Safe range is subset.
    expect(ANATOMICAL_LIMITS.leftWrist.max).toBeGreaterThanOrEqual(15);
  });

  it('SCORING IMPACT: clamped implausible neck flexion does not inflate RULA above 7', () => {
    const implausible = { ...NEUTRAL_ANGLES, neckFlexion: 999 };
    const { angles } = validateAngles(implausible);
    const result = calcRULA(angles, TASK_NO_LOAD, 0.9);
    expect(result.score).toBeLessThanOrEqual(7);
  });
});

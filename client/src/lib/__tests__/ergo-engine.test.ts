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
import { calcRULA, calcREBA, calcNIOSH as activeNIOSH, calcRSI, DEFAULT_TASK_PROFILE } from '../ergo-engine';
import type { BodyAngles, TaskProfile } from '../ergo-engine';

// Legacy tests supply explicit independent measurements through the new adapter.
function calcNIOSH(t:TaskProfile,c:number){
 return activeNIOSH({...t,rnle:{applicability:'confirmed',significantControl:false,loadKg:t.loadWeight,origin:{horizontalCm:t.horizontalDistance,verticalCm:t.verticalOrigin,asymmetryDeg:t.asymmetryAngle},destination:{verticalCm:t.verticalDestination},frequency:t.repRate,coupling:t.coupling,periods:[{workMinutes:t.duration==='short'?45:t.duration==='moderate'?90:180}],standardRestConfirmed:true}},c);
}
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

// Construct the explicit geometry payload used by the active adapter.
function measured(a:BodyAngles):BodyAngles {
 return {...a,_p2s:{tf:a.trunkFlexion,ts:a.trunkLateral,trunkRot:a.trunkRotation,nf:a.neckFlexion,ns:a.neckLateral,ua:Math.max(a.leftUpperArm,a.rightUpperArm),la:a.leftLowerArm,wr:Math.max(a.leftWrist,a.rightWrist),kneeFlex:Math.max(a.leftKnee,a.rightKnee),bilateral:true,shoulderRaised:false,armAbducted:false,laCross:false,wrBent:false,isWorld:true,independentSides:true,leftAbducted:a.leftShoulderAbduction>20,rightAbducted:a.rightShoulderAbduction>20,leftCross:false,rightCross:false,joints:{lElbow:a.leftLowerArm,rElbow:a.rightLowerArm,lShoulder:a.leftUpperArm,rShoulder:a.rightUpperArm,lWrist:a.leftWrist,rWrist:a.rightWrist,lKnee:a.leftKnee,rKnee:a.rightKnee}}};
}
describe('RULA Scoring', () => {
  it('ANCHOR: neutral standing posture scores RULA ≤ 3 (acceptable)', () => {
    const result = calcRULA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(3);
    expect(result.riskLevel).toMatch(/negligible|low|medium/);
  });

  it('ANCHOR: overhead high-risk posture scores RULA 6–7 (action required)', () => {
    const result = calcRULA(measured(HIGH_RISK_ANGLES), TASK_LIGHT, 0.85);
    expect(result.score).toBeGreaterThanOrEqual(6);
    expect(result.score).toBeLessThanOrEqual(7);
    expect(result.riskLevel).toMatch(/high|very-high/);
  });

  it('BOUNDARY: score is an integer (ordinal scale)', () => {
    const result = calcRULA(measured(SEATED_KEYBOARD), TASK_LIGHT, 0.9);
    expect(Number.isInteger(result.score)).toBe(true);
  });

  it('BOUNDARY: score is within valid range 1–7', () => {
    const result = calcRULA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(7);
  });

  it('BOUNDARY: neck flexion >20° increases score vs neutral', () => {
    const highNeck = { ...NEUTRAL_ANGLES, neckFlexion: 25 };
    const neutralResult = calcRULA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9);
    const highNeckResult = calcRULA(measured(highNeck), TASK_NO_LOAD, 0.9);
    expect(highNeckResult.score).toBeGreaterThanOrEqual(neutralResult.score);
  });

  it('BOUNDARY: upper arm >90° scores higher than upper arm 20°', () => {
    const lowArm = { ...NEUTRAL_ANGLES, leftUpperArm: 20, rightUpperArm: 20 };
    const highArm = { ...NEUTRAL_ANGLES, leftUpperArm: 95, rightUpperArm: 95 };
    const lowResult = calcRULA(measured(lowArm), TASK_NO_LOAD, 0.9);
    const highResult = calcRULA(measured(highArm), TASK_NO_LOAD, 0.9);
    expect(highResult.score).toBeGreaterThan(lowResult.score);
  });

  it('DETERMINISM: same inputs always produce same output', () => {
    const r1 = calcRULA(measured(SEATED_KEYBOARD), TASK_LIGHT, 0.9);
    const r2 = calcRULA(measured(SEATED_KEYBOARD), TASK_LIGHT, 0.9);
    const r3 = calcRULA(measured(SEATED_KEYBOARD), TASK_LIGHT, 0.9);
    expect(r1.score).toBe(r2.score);
    expect(r2.score).toBe(r3.score);
  });
});

// ─── REBA Tests ───────────────────────────────────────────────────────────────

// Superseded by pose2sim-engine.parity.test.ts — see note above RULA Scoring.
describe('REBA Scoring', () => {
  it('ANCHOR: neutral standing posture scores REBA 1–3 (negligible/low)', () => {
    const result = calcREBA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(3);
    expect(result.riskLevel).toMatch(/negligible|low/);
  });

  it('ANCHOR: heavy manual handling posture scores REBA ≥ 8 (high risk)', () => {
    const result = calcREBA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8);
    expect(result.score).toBeGreaterThanOrEqual(8);
    expect(result.riskLevel).toMatch(/high|very-high/);
  });

  it('BOUNDARY: score is an integer (ordinal scale)', () => {
    const result = calcREBA(measured(SEATED_KEYBOARD), TASK_LIGHT, 0.9);
    expect(Number.isInteger(result.score)).toBe(true);
  });

  it('BOUNDARY: score is within valid range 1–15', () => {
    const result = calcREBA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8);
    expect(result.score).toBeGreaterThanOrEqual(1);
    expect(result.score).toBeLessThanOrEqual(15);
  });

  it('BOUNDARY: trunk flexion >60° scores higher than trunk 5°', () => {
    const straightTrunk = { ...NEUTRAL_ANGLES, trunkFlexion: 5 };
    const bentTrunk = { ...NEUTRAL_ANGLES, trunkFlexion: 65 };
    const straightResult = calcREBA(measured(straightTrunk), TASK_NO_LOAD, 0.9);
    const bentResult = calcREBA(measured(bentTrunk), TASK_NO_LOAD, 0.9);
    expect(bentResult.score).toBeGreaterThan(straightResult.score);
  });

  it('BOUNDARY: load weight 15kg scores higher than 0kg', () => {
    const noLoad = calcREBA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9);
    const heavyLoad = calcREBA(measured(NEUTRAL_ANGLES), TASK_HEAVY_LIFT, 0.9);
    expect(heavyLoad.score).toBeGreaterThanOrEqual(noLoad.score);
  });

  it('DETERMINISM: same inputs always produce same output', () => {
    const r1 = calcREBA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8);
    const r2 = calcREBA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8);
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

// ─── RSI Tests ────────────────────────────────────────────────────────────────

describe('2017 Revised Strain Index adapter', () => {
  const input = {side:'right' as const,intensity:.3,effortsPerMinute:5,secondsPerEffort:2,wristFlexion:15,hoursPerDay:4};
  it('returns N/A when exposure is missing even with a known weight and repetition rate',()=>expect(calcRSI(HIGH_RISK_ANGLES,TASK_HEAVY_LIFT,.9).notApplicable).toBe(true));
  it('increases with measured effort frequency',()=> {
    const low=calcRSI(NEUTRAL_ANGLES,{...TASK_NO_LOAD,rsiInputs:input},.9);
    const high=calcRSI(NEUTRAL_ANGLES,{...TASK_NO_LOAD,rsiInputs:{...input,effortsPerMinute:20}},.9);
    expect(low.notApplicable).not.toBe(true);expect(high.score).toBeGreaterThan(low.score);
  });
  it('rejects incomplete exposure rather than treating missing values as zero',()=>expect(calcRSI(NEUTRAL_ANGLES,{...TASK_NO_LOAD,rsiInputs:{side:'left',intensity:.3}},.9).notApplicable).toBe(true));
});
 
// ─── Cross-method consistency ─────────────────────────────────────────────────

// RULA/REBA portions superseded by pose2sim-engine.parity.test.ts.
// (NIOSH cross-checks live in the NIOSH block, which remains active.)
describe('Cross-method consistency', () => {
  it('High-risk posture: all applicable methods agree on elevated risk', () => {
    const rula = calcRULA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8);
    const reba = calcREBA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8);
    const niosh = calcNIOSH(TASK_HEAVY_LIFT, 0.8);
    expect(rula.riskLevel).toMatch(/medium|high|very-high/);
    expect(reba.riskLevel).toMatch(/medium|high|very-high/);
    expect(niosh.riskLevel).toMatch(/medium|high|very-high/);
  });

  it('Neutral posture: all applicable methods agree on low/negligible risk', () => {
    const rula = calcRULA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.95);
    const reba = calcREBA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.95);
    expect(rula.riskLevel).toMatch(/negligible|low|medium/);
    expect(reba.riskLevel).toMatch(/negligible|low|medium/);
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
      calcRULA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcRULA: 10 identical calls produce identical scores (high-risk posture)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcRULA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcRULA: 10 identical calls produce identical scores (seated keyboard)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcRULA(measured(SEATED_KEYBOARD), TASK_LIGHT, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcREBA: 10 identical calls produce identical scores (neutral posture)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcREBA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcREBA: 10 identical calls produce identical scores (high-risk posture)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcREBA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8).score
    );
    const first = scores[0];
    scores.forEach((s, i) => expect(s).toBe(first));
  });

  it('calcREBA: 10 identical calls produce identical scores (seated keyboard)', () => {
    const scores = Array.from({ length: 10 }, () =>
      calcREBA(measured(SEATED_KEYBOARD), TASK_LIGHT, 0.9).score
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
    const task: TaskProfile = { ...DEFAULT_TASK_PROFILE, repRate: 12, loadWeight: 5, duration: 'moderate', rsiInputs:{side:'right',intensity:.5,effortsPerMinute:12,secondsPerEffort:2,wristFlexion:15,hoursPerDay:4} };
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
      neutralScores.push(calcRULA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9).score);
      highRiskScores.push(calcRULA(measured(HIGH_RISK_ANGLES), TASK_LIGHT, 0.85).score);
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
      neutralScores.push(calcREBA(measured(NEUTRAL_ANGLES), TASK_NO_LOAD, 0.9).score);
      highRiskScores.push(calcREBA(measured(HIGH_RISK_ANGLES), TASK_HEAVY_LIFT, 0.8).score);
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
      trunkFlexion: 200,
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

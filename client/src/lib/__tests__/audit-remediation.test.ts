import { describe, it, expect } from 'vitest';
import { calcNIOSH, extractAngles, computeSnapshot, validateAngles, normalizeMediaPipeWorld, buildBodyRegions, summarizeSession, MOTION_PROFILES, DEFAULT_TASK_PROFILE, type ErgoSnapshot, type Landmarks } from '../ergo-engine';

// Simple straight standing pose; arms hang down, fingers continue forearms.
function upright(): Landmarks {
  const lm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 1 }));
  const set = (i: number, x: number, y: number, z = 0) => { lm[i] = { x, y, z, visibility: 1 }; };
  for (const [side, x] of [[0, -.2], [1, .2]]) {
    set(11 + side, x, 1.5); set(13 + side, x, 1.2); set(15 + side, x, .9); set(19 + side, x, .8);
    set(23 + side, x, 1); set(25 + side, x, .5); set(27 + side, x, 0);
    set(7 + side, x / 2, 1.7);
  }
  return lm;
}
const task = { ...DEFAULT_TASK_PROFILE, loadWeight: 10, verticalOrigin: 75, verticalDestination: 100 };
const ni = (patch: Partial<typeof task>) => {
 const t={...task,...patch};
 return calcNIOSH({...t,rnle:{applicability:'confirmed',significantControl:true,loadKg:t.loadWeight,origin:{horizontalCm:t.horizontalDistance,verticalCm:t.verticalOrigin,asymmetryDeg:t.asymmetryAngle},destination:{horizontalCm:25,verticalCm:t.verticalDestination,asymmetryDeg:0},frequency:t.repRate,coupling:t.coupling,periods:[{workMinutes:t.duration==='short'?45:t.duration==='moderate'?90:180}],standardRestConfirmed:true}},.95);
};

describe('Audit remediation: geometry and report consistency', () => {
  it('uses knee flexion 0 for straight legs under every profile', () => {
    const { angles } = extractAngles(upright(), true);
    expect(angles.leftKnee).toBeCloseTo(0, 5);
    expect(angles.rightKnee).toBeCloseTo(0, 5);
    expect(angles.leftWrist).toBeCloseTo(angles.rightWrist, 5);
    for (const profile of Object.values(MOTION_PROFILES)) {
      expect(validateAngles(angles, profile).angles.leftKnee).toBeCloseTo(0, 5);
      const snap = computeSnapshot(upright(), task, profile, true)!;
      expect(snap).not.toBeNull();
      const knee = buildBodyRegions([snap]).find(r => r.region === 'Knees')!;
      expect(knee.score).toBe(0);
      expect(knee.primaryAngles).toBe('Bend: 0.0°');
    }
  });
  it('accepts neutral MediaPipe Y-down poses from front, oblique, and side views', () => {
    for (const yaw of [0, Math.PI / 4, Math.PI / 2, Math.PI]) {
      const raw = upright().map(p => ({
        ...p, y: -p.y,
        x: p.x * Math.cos(yaw) - p.z * Math.sin(yaw),
        z: p.x * Math.sin(yaw) + p.z * Math.cos(yaw),
      }));
      const normalized = normalizeMediaPipeWorld(raw);
      const { angles } = extractAngles(normalized, true);
      expect(angles.neckFlexion).toBeLessThan(1);
      expect(angles.trunkRotation).toBeLessThan(1);
      expect(angles.leftKnee).toBeCloseTo(0, 5);
      expect(computeSnapshot(normalized, task, undefined, true)).not.toBeNull();
    }
  });
  it('does not remove real shoulder-to-pelvis rotation', () => {
    const raw = upright().map(p => ({ ...p, y: -p.y }));
    const yaw = Math.PI / 6;
    for (const i of [7, 8, 11, 12, 13, 14, 15, 16, 19, 20]) {
      const p = raw[i]; raw[i] = { ...p, x: p.x * Math.cos(yaw), z: p.x * Math.sin(yaw) };
    }
    expect(extractAngles(normalizeMediaPipeWorld(raw), true).angles.trunkRotation).toBeCloseTo(30, 3);
  });
  it('uses a symmetric two-point hand axis for neutral wrists',()=>{
    const lm=upright();
    for(const [side,x] of [[0,-.2],[1,.2]]) {
      lm[19+side]={x:x+.04,y:.80,z:0,visibility:1};
      lm[17+side]={x:x-.04,y:.80,z:0,visibility:1};
    }
    const {angles}=extractAngles(lm,true);
    expect(angles.leftWrist).toBeCloseTo(0,4);
    expect(angles.rightWrist).toBeCloseTo(0,4);
    expect(angles._p2s?.wrBent).toBe(false);
  });
  it('distinguishes estimated neck extension from forward inclination',()=>{
    const lm=upright();
    lm[7]={x:-.1,y:1.7,z:-.1,visibility:1};
    lm[8]={x:.1,y:1.7,z:-.1,visibility:1};
    lm[0]={x:0,y:1.7,z:.05,visibility:1};
    const back=extractAngles(lm,true).angles;
    expect(back._p2s?.neckRelativeSigned).toBeLessThan(-20);
    expect(back._p2s?.neckVertical).toBeGreaterThan(20);
    lm[7].z=.1; lm[8].z=.1; lm[0].z=.25;
    expect(extractAngles(lm,true).angles._p2s?.neckRelativeSigned).toBeGreaterThan(20);
  });
  it('measures hip bend separately from trunk inclination',()=>{
    const lm=upright();
    for(const [side,x] of [[0,-.2],[1,.2]]) {
      lm[25+side]={x,y:1,z:.5,visibility:1};
      lm[27+side]={x,y:.5,z:.5,visibility:1};
    }
    const {angles}=extractAngles(lm,true);
    expect(angles.trunkFlexion).toBeLessThan(1);
    expect(angles.hipFlexion).toBeCloseTo(90,2);
    const seated=computeSnapshot(lm,{...task,seatedSupport:true},undefined,true)!;
    const standing=computeSnapshot(lm,task,undefined,true)!;
    expect(seated.reba.components.legs).toBeLessThan(standing.reba.components.legs);
    expect(buildBodyRegions([seated],{...task,seatedSupport:true}).some(r=>r.region==='Knees')).toBe(false);
  });
  it('does not report sustained scores across missing source-time samples',()=>{
    const snap=computeSnapshot(upright(),task,undefined,true)!;
    const sparse=[0,2,4].map(i=>({...snap,timestamp:i*1000/3,sampleIndex:i}));
    const record=summarizeSession(sparse,task,6,'video-upload',{attemptedSamples:18});
    expect(record.sustainedPeakRula).toBeNull();
    expect(record.sustainedPeakReba).toBeNull();
    expect(record.provisional).toBe(true);
    expect(record.peakAngles?.leftLowerArm).toBeDefined();
    expect(record.actions).toHaveLength(1);
  });
  it('does not clamp unexpected genuine knee flexion into a task band', () => {
    const { angles } = extractAngles(upright(), true);
    expect(validateAngles({ ...angles, leftKnee: 100 }, MOTION_PROFILES['standing-carry']).angles.leftKnee).toBe(100);
    expect(validateAngles({ ...angles, leftKnee: NaN }).lowConfidence).toBe(true);
  });
  it('rejects malformed tracking data rather than assigning risk to fabricated angles', () => {
    expect(computeSnapshot([], task)).toBeNull();
    const lm = upright(); lm[25].x = NaN;
    expect(computeSnapshot(lm, task)).toBeNull();
  });
  it('retains early risk peaks beyond 300 snapshots and accounts for missing samples', () => {
    const sample = computeSnapshot(upright(), task, undefined, true)!;
    const snaps: ErgoSnapshot[] = Array.from({ length: 400 }, (_, i) => ({ ...sample, timestamp: i * 2000, rula: { ...sample.rula, score: i === 2 ? 7 : 2 }, reba: { ...sample.reba, score: i === 2 ? 12 : 2 } }));
    const record = summarizeSession(snaps, task, 1600, 'camera', { attemptedSamples: 800 });
    expect(record.peakRula).toBe(7);
    expect(record.peakReba).toBe(12);
    expect(record.peakRulaFrame).toBe(2);
    expect(record.snapshots).toHaveLength(400);
    expect(record.trackingCoveragePct).toBe(50);
    expect(record.trackingQuality).toBe('poor');
    expect(record.sustainedPeakRula).toBe(2);
  });
});

describe('RNLE 2021 manual: Tables 5 and 7, boundary checks', () => {
  it('uses all six frequency columns and the 75 cm boundary', () => {
    expect(ni({ repRate: 13, verticalOrigin: 50 }).components.originFM).toBe(0);
    expect(ni({ repRate: 13, verticalOrigin: 75 }).components.FM).toBe(.34);
    expect(ni({ repRate: 11, duration: 'moderate', verticalOrigin: 50 }).components.FM).toBe(0);
    expect(ni({ repRate: 11, duration: 'moderate' }).components.FM).toBe(.23);
    expect(ni({ repRate: 9, duration: 'long', verticalOrigin: 50 }).components.FM).toBe(0);
    expect(ni({ repRate: 9, duration: 'long' }).components.FM).toBe(.15);
    expect(ni({ repRate: 5.5 }).components.FM).toBeCloseTo(.775, 5);
  });
  it('uses the correct coupling and distance multipliers', () => {
    expect(ni({ coupling: 'fair', verticalOrigin: 50 }).components.originCM).toBe(.95);
    expect(ni({ coupling: 'fair', verticalOrigin: 75 }).components.CM).toBe(1);
    expect(ni({ verticalDestination: 85 }).components.DM).toBe(1);
    expect(ni({ asymmetryAngle: -30 }).components.AM).toBeCloseTo(.904, 5);
  });
  it('marks out-of-range lifting conditions as no valid index, not a safe lift', () => {
    for (const patch of [{ horizontalDistance: 64 }, { verticalOrigin: 176 }, { verticalDestination: 176 }, { asymmetryAngle: 136 }, { repRate: 16 }, { verticalOrigin: 50, repRate: 13 }]) {
      const result = ni(patch);
      expect(result.notApplicable).toBe(true);
      expect(result.riskLevel).toBe('very-high');
      expect(result.components.RWL).toBe(0);
    }
  });
});

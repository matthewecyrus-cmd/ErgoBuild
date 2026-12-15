/**
 * scoring-engine.test.ts — Exhaustive source-verified tests for every lookup
 * table cell, scoring boundary, and modifier combination.
 *
 * Sources:
 *   - McAtamney & Corlett (1993) RULA — Table A, B, C
 *   - Hignett & McAtamney (2000) REBA — Table A, B, C
 *   - Meat Institute RULA/REBA Documentation Tools
 *   - Garg, Moore & Kapellusch (2017) Revised Strain Index
 */

import { describe, it, expect } from 'vitest';
import {
  scoreRula, scoreReba,
  anglesToRulaWorksheet, anglesToRebaWorksheet,
  RULA_TABLE_A, RULA_TABLE_B, RULA_TABLE_C,
  REBA_TABLE_A, REBA_TABLE_B, REBA_TABLE_C,
  type RulaWorksheet, type RebaWorksheet,
  type P2SAngles, type P2STaskInputs,
} from '../pose2sim-engine';
import {
  calcRevisedSI, calcIM, calcEM, calcDM, calcPM, calcHM,
  type RsiInputs,
} from '../rsi-engine';

// ═══════════════════════════════════════════════════════════════════════════
// RULA TABLE A — Exhaustive 4D cell verification
// McAtamney & Corlett (1993), 6×3×4×2 = 144 cells
// ═══════════════════════════════════════════════════════════════════════════

describe('RULA Table A — every cell (144 cells, both twist states)', () => {
  // Published values: [ua][la][wr] → [twist1, twist2]
  const PUBLISHED_A: Record<string, [number, number]> = {
    '1,1,1': [1, 2], '1,1,2': [2, 2], '1,1,3': [2, 3], '1,1,4': [3, 3],
    '1,2,1': [2, 2], '1,2,2': [2, 2], '1,2,3': [3, 3], '1,2,4': [3, 3],
    '1,3,1': [2, 3], '1,3,2': [3, 3], '1,3,3': [3, 3], '1,3,4': [4, 4],
    '2,1,1': [2, 3], '2,1,2': [3, 3], '2,1,3': [3, 4], '2,1,4': [4, 4],
    '2,2,1': [3, 3], '2,2,2': [3, 3], '2,2,3': [3, 4], '2,2,4': [4, 4],
    '2,3,1': [3, 4], '2,3,2': [4, 4], '2,3,3': [4, 4], '2,3,4': [5, 5],
    '3,1,1': [3, 3], '3,1,2': [4, 4], '3,1,3': [4, 4], '3,1,4': [5, 5],
    '3,2,1': [3, 4], '3,2,2': [4, 4], '3,2,3': [4, 4], '3,2,4': [5, 5],
    '3,3,1': [4, 4], '3,3,2': [4, 4], '3,3,3': [4, 5], '3,3,4': [5, 5],
    '4,1,1': [4, 4], '4,1,2': [4, 4], '4,1,3': [4, 5], '4,1,4': [5, 5],
    '4,2,1': [4, 4], '4,2,2': [4, 4], '4,2,3': [4, 5], '4,2,4': [5, 5],
    '4,3,1': [4, 4], '4,3,2': [4, 5], '4,3,3': [5, 5], '4,3,4': [6, 6],
    '5,1,1': [5, 5], '5,1,2': [5, 5], '5,1,3': [5, 6], '5,1,4': [6, 7],
    '5,2,1': [5, 6], '5,2,2': [6, 6], '5,2,3': [6, 7], '5,2,4': [7, 7],
    '5,3,1': [6, 6], '5,3,2': [6, 7], '5,3,3': [7, 7], '5,3,4': [7, 8],
    '6,1,1': [7, 7], '6,1,2': [7, 7], '6,1,3': [7, 8], '6,1,4': [8, 9],
    '6,2,1': [8, 8], '6,2,2': [8, 8], '6,2,3': [8, 9], '6,2,4': [9, 9],
    '6,3,1': [9, 9], '6,3,2': [9, 9], '6,3,3': [9, 9], '6,3,4': [9, 9],
  };

  for (const [key, [t1, t2]] of Object.entries(PUBLISHED_A)) {
    const [ua, la, wr] = key.split(',').map(Number);
    it(`UA=${ua} LA=${la} WR=${wr} twist=1 → ${t1}`, () => {
      expect(RULA_TABLE_A[ua - 1][la - 1][wr - 1][0]).toBe(t1);
    });
    it(`UA=${ua} LA=${la} WR=${wr} twist=2 → ${t2}`, () => {
      expect(RULA_TABLE_A[ua - 1][la - 1][wr - 1][1]).toBe(t2);
    });
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// RULA TABLE B — Exhaustive 3D cell verification
// McAtamney & Corlett (1993), 6×6×2 = 72 cells
// ═══════════════════════════════════════════════════════════════════════════

describe('RULA Table B — every cell (72 cells)', () => {
  // Published values: [neck][trunk] → [legs1, legs2]
  const PUBLISHED_B: number[][][] = [
    // Neck=1
    [[1, 3], [2, 3], [3, 4], [5, 5], [6, 6], [7, 7]],
    // Neck=2
    [[2, 3], [2, 3], [4, 5], [5, 5], [6, 7], [7, 7]],
    // Neck=3
    [[3, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 7]],
    // Neck=4
    [[5, 5], [5, 6], [6, 7], [7, 7], [7, 7], [8, 8]],
    // Neck=5
    [[7, 7], [7, 7], [7, 8], [8, 8], [8, 8], [8, 8]],
    // Neck=6
    [[8, 8], [8, 8], [8, 8], [8, 9], [9, 9], [9, 9]],
  ];

  for (let nk = 1; nk <= 6; nk++) {
    for (let tr = 1; tr <= 6; tr++) {
      for (let lg = 1; lg <= 2; lg++) {
        const expected = PUBLISHED_B[nk - 1][tr - 1][lg - 1];
        it(`NK=${nk} TR=${tr} LG=${lg} → ${expected}`, () => {
          expect(RULA_TABLE_B[nk - 1][tr - 1][lg - 1]).toBe(expected);
        });
      }
    }
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// RULA TABLE C — Exhaustive 2D cell verification
// McAtamney & Corlett (1993), 8×7 = 56 cells
// ═══════════════════════════════════════════════════════════════════════════

describe('RULA Table C — every cell (56 cells)', () => {
  const PUBLISHED_C: number[][] = [
    [1, 2, 3, 3, 4, 5, 5],
    [2, 2, 3, 4, 4, 5, 5],
    [3, 3, 3, 4, 4, 5, 6],
    [3, 3, 3, 4, 5, 6, 6],
    [4, 4, 4, 5, 6, 7, 7],
    [4, 4, 5, 6, 6, 7, 7],
    [5, 5, 6, 6, 7, 7, 7],
    [5, 5, 6, 7, 7, 7, 7],
  ];

  for (let was = 1; was <= 8; was++) {
    for (let ntls = 1; ntls <= 7; ntls++) {
      const expected = PUBLISHED_C[was - 1][ntls - 1];
      it(`WAS=${was} NTLS=${ntls} → ${expected}`, () => {
        expect(RULA_TABLE_C[was - 1][ntls - 1]).toBe(expected);
      });
    }
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// REBA TABLE A — Exhaustive 3D cell verification
// Hignett & McAtamney (2000), 5×3×4 = 60 cells
// ═══════════════════════════════════════════════════════════════════════════

describe('REBA Table A — every cell (60 cells)', () => {
  const PUBLISHED_REBA_A: number[][][] = [
    // Trunk=1
    [[1, 2, 3, 4], [1, 2, 3, 4], [3, 3, 5, 6]],
    // Trunk=2
    [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],
    // Trunk=3
    [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],
    // Trunk=4
    [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
    // Trunk=5
    [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],
  ];

  for (let tr = 1; tr <= 5; tr++) {
    for (let nk = 1; nk <= 3; nk++) {
      for (let lg = 1; lg <= 4; lg++) {
        const expected = PUBLISHED_REBA_A[tr - 1][nk - 1][lg - 1];
        it(`TR=${tr} NK=${nk} LG=${lg} → ${expected}`, () => {
          expect(REBA_TABLE_A[tr - 1][nk - 1][lg - 1]).toBe(expected);
        });
      }
    }
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// REBA TABLE B — Exhaustive 3D cell verification
// Hignett & McAtamney (2000), 6×2×3 = 36 cells
// ═══════════════════════════════════════════════════════════════════════════

describe('REBA Table B — every cell (36 cells)', () => {
  const PUBLISHED_REBA_B: number[][][] = [
    [[1, 2, 2], [1, 2, 3]],     // UA=1
    [[1, 2, 3], [2, 3, 4]],     // UA=2
    [[3, 4, 5], [4, 5, 5]],     // UA=3
    [[4, 5, 5], [5, 6, 7]],     // UA=4
    [[6, 7, 8], [7, 8, 8]],     // UA=5
    [[7, 8, 8], [8, 9, 9]],     // UA=6
  ];

  for (let ua = 1; ua <= 6; ua++) {
    for (let la = 1; la <= 2; la++) {
      for (let wr = 1; wr <= 3; wr++) {
        const expected = PUBLISHED_REBA_B[ua - 1][la - 1][wr - 1];
        it(`UA=${ua} LA=${la} WR=${wr} → ${expected}`, () => {
          expect(REBA_TABLE_B[ua - 1][la - 1][wr - 1]).toBe(expected);
        });
      }
    }
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// REBA TABLE C — Exhaustive 2D cell verification
// Hignett & McAtamney (2000), 12×12 = 144 cells
// ═══════════════════════════════════════════════════════════════════════════

describe('REBA Table C — every cell (144 cells)', () => {
  const PUBLISHED_REBA_C: number[][] = [
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
    [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
    [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
    [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],
    [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12],
    [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
    [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
  ];

  for (let sA = 1; sA <= 12; sA++) {
    for (let sB = 1; sB <= 12; sB++) {
      const expected = PUBLISHED_REBA_C[sA - 1][sB - 1];
      it(`A=${sA} B=${sB} → ${expected}`, () => {
        expect(REBA_TABLE_C[sA - 1][sB - 1]).toBe(expected);
      });
    }
  }
});

// ═══════════════════════════════════════════════════════════════════════════
// PURE SCORING FUNCTION TESTS
// ═══════════════════════════════════════════════════════════════════════════

describe('scoreRula — pure worksheet scoring', () => {
  it('minimum inputs (all 1s, twist=1, no force/muscle) → score 1', () => {
    const ws: RulaWorksheet = { upperArm: 1, lowerArm: 1, wrist: 1, wristTwist: 1, neck: 1, trunk: 1, legs: 1, muscleUse: 0, forceLoad: 0 };
    const r = scoreRula(ws);
    expect(r.poseScoreA).toBe(1); // Table A[1][1][1][1]
    expect(r.poseScoreB).toBe(1); // Table B[1][1][1]
    expect(r.wristArmScore).toBe(1); // 1 + 0 + 0
    expect(r.neckTrunkLegScore).toBe(1); // 1 + 0 + 0
    expect(r.fs).toBe(1); // Table C[1][1]
  });

  it('minimum inputs with twist=2 → poseScoreA = 2', () => {
    const ws: RulaWorksheet = { upperArm: 1, lowerArm: 1, wrist: 1, wristTwist: 2, neck: 1, trunk: 1, legs: 1, muscleUse: 0, forceLoad: 0 };
    const r = scoreRula(ws);
    expect(r.poseScoreA).toBe(2); // Table A[1][1][1][2]
  });

  it('muscle use adds +1 to both side scores', () => {
    const base: RulaWorksheet = { upperArm: 1, lowerArm: 1, wrist: 1, wristTwist: 1, neck: 1, trunk: 1, legs: 1, muscleUse: 0, forceLoad: 0 };
    const withMuscle: RulaWorksheet = { ...base, muscleUse: 1 };
    const rBase = scoreRula(base);
    const rMuscle = scoreRula(withMuscle);
    expect(rMuscle.wristArmScore).toBe(rBase.wristArmScore + 1);
    expect(rMuscle.neckTrunkLegScore).toBe(rBase.neckTrunkLegScore + 1);
  });

  it('force/load levels: 0, +1, +2, +3 all applied correctly', () => {
    const base: RulaWorksheet = { upperArm: 2, lowerArm: 1, wrist: 2, wristTwist: 1, neck: 2, trunk: 2, legs: 1, muscleUse: 0, forceLoad: 0 };
    const r0 = scoreRula({ ...base, forceLoad: 0 });
    const r1 = scoreRula({ ...base, forceLoad: 1 });
    const r2 = scoreRula({ ...base, forceLoad: 2 });
    const r3 = scoreRula({ ...base, forceLoad: 3 });
    expect(r1.wristArmScore).toBe(r0.wristArmScore + 1);
    expect(r2.wristArmScore).toBe(r0.wristArmScore + 2);
    expect(r3.wristArmScore).toBe(r0.wristArmScore + 3);
  });

  it('worst case (all max) → score 7', () => {
    const ws: RulaWorksheet = { upperArm: 6, lowerArm: 3, wrist: 4, wristTwist: 2, neck: 6, trunk: 6, legs: 2, muscleUse: 1, forceLoad: 3 };
    const r = scoreRula(ws);
    expect(r.fs).toBe(7);
  });

  it('wristArmScore capped at 8', () => {
    const ws: RulaWorksheet = { upperArm: 6, lowerArm: 3, wrist: 4, wristTwist: 2, neck: 1, trunk: 1, legs: 1, muscleUse: 1, forceLoad: 3 };
    const r = scoreRula(ws);
    expect(r.wristArmScore).toBeLessThanOrEqual(8);
  });

  it('neckTrunkLegScore capped at 9', () => {
    const ws: RulaWorksheet = { upperArm: 1, lowerArm: 1, wrist: 1, wristTwist: 1, neck: 6, trunk: 6, legs: 2, muscleUse: 1, forceLoad: 3 };
    const r = scoreRula(ws);
    expect(r.neckTrunkLegScore).toBeLessThanOrEqual(9);
  });

  it('worksheet is returned in result', () => {
    const ws: RulaWorksheet = { upperArm: 3, lowerArm: 2, wrist: 2, wristTwist: 1, neck: 2, trunk: 3, legs: 1, muscleUse: 1, forceLoad: 1 };
    const r = scoreRula(ws);
    expect(r.worksheet).toEqual(ws);
  });
});

describe('scoreReba — pure worksheet scoring', () => {
  it('minimum inputs → score 1', () => {
    const ws: RebaWorksheet = { neck: 1, trunk: 1, legs: 1, upperArm: 1, lowerArm: 1, wrist: 1, forceLoad: 0, coupling: 0, activity: 0 };
    const r = scoreReba(ws);
    expect(r.postureScoreA).toBe(1);
    expect(r.postureScoreB).toBe(1);
    expect(r.scoreA).toBe(1);
    expect(r.scoreB).toBe(1);
    expect(r.fs).toBe(1);
  });

  it('coupling 0-3 all applied correctly', () => {
    const base: RebaWorksheet = { neck: 1, trunk: 2, legs: 1, upperArm: 2, lowerArm: 1, wrist: 1, forceLoad: 0, coupling: 0, activity: 0 };
    const c0 = scoreReba({ ...base, coupling: 0 });
    const c1 = scoreReba({ ...base, coupling: 1 });
    const c2 = scoreReba({ ...base, coupling: 2 });
    const c3 = scoreReba({ ...base, coupling: 3 });
    expect(c1.scoreB).toBe(c0.scoreB + 1);
    expect(c2.scoreB).toBe(c0.scoreB + 2);
    expect(c3.scoreB).toBe(c0.scoreB + 3);
  });

  it('unacceptable coupling (3) is higher than poor (2)', () => {
    const base: RebaWorksheet = { neck: 2, trunk: 3, legs: 2, upperArm: 3, lowerArm: 2, wrist: 2, forceLoad: 1, coupling: 2, activity: 1 };
    const poor = scoreReba(base);
    const unacceptable = scoreReba({ ...base, coupling: 3 });
    expect(unacceptable.fs).toBeGreaterThanOrEqual(poor.fs);
  });

  it('activity 0-3 each adds to final score', () => {
    const base: RebaWorksheet = { neck: 2, trunk: 2, legs: 1, upperArm: 2, lowerArm: 1, wrist: 1, forceLoad: 0, coupling: 0, activity: 0 };
    const a0 = scoreReba({ ...base, activity: 0 });
    const a1 = scoreReba({ ...base, activity: 1 });
    const a2 = scoreReba({ ...base, activity: 2 });
    const a3 = scoreReba({ ...base, activity: 3 });
    expect(a1.fs).toBe(a0.fs + 1);
    expect(a2.fs).toBe(a0.fs + 2);
    expect(a3.fs).toBe(a0.fs + 3);
  });

  it('force/load with shock (+1) correctly added', () => {
    const base: RebaWorksheet = { neck: 2, trunk: 3, legs: 2, upperArm: 3, lowerArm: 1, wrist: 2, forceLoad: 2, coupling: 0, activity: 0 };
    const withShock: RebaWorksheet = { ...base, forceLoad: 3 };
    const rBase = scoreReba(base);
    const rShock = scoreReba(withShock);
    expect(rShock.scoreA).toBe(rBase.scoreA + 1);
  });

  it('scoreA capped at 12', () => {
    const ws: RebaWorksheet = { neck: 3, trunk: 5, legs: 4, upperArm: 1, lowerArm: 1, wrist: 1, forceLoad: 3, coupling: 0, activity: 0 };
    const r = scoreReba(ws);
    expect(r.scoreA).toBeLessThanOrEqual(12);
  });

  it('scoreB capped at 12', () => {
    const ws: RebaWorksheet = { neck: 1, trunk: 1, legs: 1, upperArm: 6, lowerArm: 2, wrist: 3, forceLoad: 0, coupling: 3, activity: 0 };
    const r = scoreReba(ws);
    expect(r.scoreB).toBeLessThanOrEqual(12);
  });

  it('final score capped at 15', () => {
    const ws: RebaWorksheet = { neck: 3, trunk: 5, legs: 4, upperArm: 6, lowerArm: 2, wrist: 3, forceLoad: 3, coupling: 3, activity: 3 };
    const r = scoreReba(ws);
    expect(r.fs).toBeLessThanOrEqual(15);
  });

  it('worst case → score 15', () => {
    const ws: RebaWorksheet = { neck: 3, trunk: 5, legs: 4, upperArm: 6, lowerArm: 2, wrist: 3, forceLoad: 3, coupling: 3, activity: 3 };
    const r = scoreReba(ws);
    expect(r.fs).toBe(15);
  });
});

// ═══════════════════════════════════════════════════════════════════════════
// ANGLE-TO-WORKSHEET MAPPER TESTS
// ═══════════════════════════════════════════════════════════════════════════

/** Minimal P2SAngles fixture for testing. */
function makeAngles(overrides: Partial<P2SAngles> = {}): P2SAngles {
  return {
    tf: 0, ts: 0, trunkRot: 0, nf: 5, ns: 0,
    ua: 15, la: 80, wr: 10, kneeFlex: 5,
    bilateral: true, shoulderRaised: false, armAbducted: false,
    laCross: false, wrBent: false,
    joints: { rElbow: 0, lElbow: 0, rShoulder: 0, lShoulder: 0, rWrist: 0, lWrist: 0, rKnee: 0, lKnee: 0 },
    isWorld: true,
    ...overrides,
  };
}

describe('anglesToRulaWorksheet — modifier tests', () => {
  it('arm support reduces upper arm score by 1', () => {
    const ang = makeAngles({ ua: 30 }); // ua=30 → band 2
    const wsNoSupport = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0 });
    const wsWithSupport = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, armSupported: true });
    expect(wsWithSupport.upperArm).toBe(wsNoSupport.upperArm - 1);
  });

  it('arm support cannot reduce below 1', () => {
    const ang = makeAngles({ ua: 10 }); // ua=10 → band 1
    const ws = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, armSupported: true });
    expect(ws.upperArm).toBe(1);
  });

  it('neck twist adds +1 to neck score', () => {
    const ang = makeAngles({ nf: 15 }); // nk = 2
    const wsNoTwist = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0 });
    const wsWithTwist = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, neckTwist: true });
    expect(wsWithTwist.neck).toBe(wsNoTwist.neck + 1);
  });

  it('wrist twist override changes Table A lookup', () => {
    const ang = makeAngles();
    const ws1 = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, wristTwist: 1 });
    const ws2 = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, wristTwist: 2 });
    expect(ws1.wristTwist).toBe(1);
    expect(ws2.wristTwist).toBe(2);
  });

  it('forceLoadScore override takes precedence over legacy load mapping', () => {
    const ang = makeAngles();
    const ws = anglesToRulaWorksheet(ang, { load: 1, freq: 0, grip: 0, forceLoadScore: 2 });
    expect(ws.forceLoad).toBe(2); // override wins over legacy load=1→+1
  });

  it('shock force sets forceLoad to 3', () => {
    const ang = makeAngles();
    const ws = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, shockForce: true });
    expect(ws.forceLoad).toBe(3);
  });

  it('static posture flag overrides legacy freq for muscle use', () => {
    const ang = makeAngles();
    const ws = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, staticPosture: true });
    expect(ws.muscleUse).toBe(1);
  });

  it('repeated action flag sets muscle use', () => {
    const ang = makeAngles();
    const ws = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, repeatedAction: true });
    expect(ws.muscleUse).toBe(1);
  });

  it('trunk twist override takes precedence over CV trunkRot', () => {
    const ang = makeAngles({ trunkRot: 5 }); // CV says no twist
    const ws = anglesToRulaWorksheet(ang, { load: 0, freq: 0, grip: 0, trunkTwist: true });
    // trunkTwist=true should add +1 regardless of low CV rotation
    expect(ws.trunk).toBeGreaterThan(1); // base trunk=1 (tf=0), +1 for twist = 2
  });
});

describe('anglesToRebaWorksheet — modifier tests', () => {
  it('unacceptable coupling (score=3) from couplingScore override', () => {
    const ang = makeAngles();
    const ws = anglesToRebaWorksheet(ang, { load: 0, freq: 0, grip: 0, couplingScore: 3 });
    expect(ws.coupling).toBe(3);
  });

  it('individual activity flags sum correctly', () => {
    const ang = makeAngles();
    const ws = anglesToRebaWorksheet(ang, {
      load: 0, freq: 0, grip: 0,
      activityStatic: true, activityRepeated: true, activityRapidChange: true,
    });
    expect(ws.activity).toBe(3);
  });

  it('single activity flag gives 1', () => {
    const ang = makeAngles();
    const ws = anglesToRebaWorksheet(ang, { load: 0, freq: 0, grip: 0, activityStatic: true });
    expect(ws.activity).toBe(1);
  });

  it('shock force adds +1 to REBA force score', () => {
    const ang = makeAngles();
    const ws = anglesToRebaWorksheet(ang, { load: 1, freq: 0, grip: 0, shockForce: true });
    expect(ws.forceLoad).toBe(2); // load=1 + shock=+1
  });

  it('REBA arm support reduces upper arm score', () => {
    const ang = makeAngles({ ua: 30 }); // band 2
    const ws = anglesToRebaWorksheet(ang, { load: 0, freq: 0, grip: 0, armSupported: true });
    expect(ws.upperArm).toBe(1); // 2 - 1 = 1
  });
});

// ═══════════════════════════════════════════════════════════════════════════
// RULA SCORING BOUNDARY TESTS — angle thresholds
// ═══════════════════════════════════════════════════════════════════════════

describe('RULA angle-to-score boundaries', () => {
  const baseTi: P2STaskInputs = { load: 0, freq: 0, grip: 0 };

  it('upper arm bands: ≤20°→1, ≤45°→2, ≤90°→3, >90°→4', () => {
    expect(anglesToRulaWorksheet(makeAngles({ ua: 15 }), baseTi).upperArm).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ ua: 20 }), baseTi).upperArm).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ ua: 21 }), baseTi).upperArm).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ ua: 45 }), baseTi).upperArm).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ ua: 46 }), baseTi).upperArm).toBe(3);
    expect(anglesToRulaWorksheet(makeAngles({ ua: 90 }), baseTi).upperArm).toBe(3);
    expect(anglesToRulaWorksheet(makeAngles({ ua: 91 }), baseTi).upperArm).toBe(4);
  });

  it('lower arm bands: 60-100°→1, else→2', () => {
    expect(anglesToRulaWorksheet(makeAngles({ la: 59 }), baseTi).lowerArm).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ la: 60 }), baseTi).lowerArm).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ la: 100 }), baseTi).lowerArm).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ la: 101 }), baseTi).lowerArm).toBe(2);
  });

  it('wrist bands: ≤0°→1, ≤15°→2, >15°→3, +bent→4', () => {
    expect(anglesToRulaWorksheet(makeAngles({ wr: 0 }), baseTi).wrist).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ wr: 10 }), baseTi).wrist).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ wr: 15 }), baseTi).wrist).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ wr: 16, wrBent: false }), baseTi).wrist).toBe(3);
    expect(anglesToRulaWorksheet(makeAngles({ wr: 16, wrBent: true }), baseTi).wrist).toBe(4);
  });

  it('neck bands: ≤10°→1, ≤20°→2, ≤30°→3, >30°→4', () => {
    expect(anglesToRulaWorksheet(makeAngles({ nf: 5 }), baseTi).neck).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ nf: 10 }), baseTi).neck).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ nf: 15 }), baseTi).neck).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ nf: 25 }), baseTi).neck).toBe(3);
    expect(anglesToRulaWorksheet(makeAngles({ nf: 35 }), baseTi).neck).toBe(4);
  });

  it('trunk bands: ≤0°→1, ≤20°→2, ≤60°→3, >60°→4', () => {
    expect(anglesToRulaWorksheet(makeAngles({ tf: 0 }), baseTi).trunk).toBe(1);
    expect(anglesToRulaWorksheet(makeAngles({ tf: 15 }), baseTi).trunk).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ tf: 20 }), baseTi).trunk).toBe(2);
    expect(anglesToRulaWorksheet(makeAngles({ tf: 45 }), baseTi).trunk).toBe(3);
    expect(anglesToRulaWorksheet(makeAngles({ tf: 65 }), baseTi).trunk).toBe(4);
  });
});

// ═══════════════════════════════════════════════════════════════════════════
// REVISED STRAIN INDEX TESTS — Continuous equations
// Garg, Moore & Kapellusch (2017), Equations 2–6, pp. 916–917
// Published anchor-point tables (Appendix A1–A5) are sample values derived
// FROM these equations, so they serve as the verification target.
// ═══════════════════════════════════════════════════════════════════════════

describe('RSI — IM continuous equation (Eq. 2) vs published Table A1', () => {
  // Input: Borg CR-10 (0–10) → I = Borg/10 (fractional %MVC/100)
  // Published anchor points from Garg et al. (2017) Table A1:
  //   Borg: 0    1     2     3     4     5     6     7     8     9     10
  //   IM:   0.40 1.57  2.62  3.71  5.02  6.70  8.79  11.51 15.08 19.70 25.61
  const published = [
    { borg: 0,  im: 0.40 },
    { borg: 1,  im: 1.57 },
    { borg: 2,  im: 2.62 },
    { borg: 3,  im: 3.71 },
    { borg: 4,  im: 5.02 },
    { borg: 5,  im: 6.70 },
    { borg: 6,  im: 8.79 },
    { borg: 7,  im: 11.51 },
    { borg: 8,  im: 15.08 },
    { borg: 9,  im: 19.70 },
    { borg: 10, im: 25.61 },
  ];

  it.each(published)('IM at Borg $borg → $im', ({ borg, im }) => {
    expect(calcIM(borg / 10)).toBeCloseTo(im, 1);
  });

  it('IM at zero intensity returns 0.40', () => {
    expect(calcIM(0)).toBe(0.40);
  });

  it('IM is monotonically increasing from Borg 0 to 10', () => {
    let prev = calcIM(0);
    for (let b = 0.5; b <= 10; b += 0.5) {
      const curr = calcIM(b / 10);
      expect(curr).toBeGreaterThan(prev);
      prev = curr;
    }
  });
});

describe('RSI — EM continuous equation (Eq. 3) vs published Table A2', () => {
  // Input: efforts per minute
  // Published anchor points:
  //   E:  0    10    20    30    40    50    60    70    80    90    100
  //   EM: 0.10 2.60  5.10  7.60  10.10 12.60 15.10 17.60 20.10 22.60 27.78
  const published = [
    { e: 0,   em: 0.10 },
    { e: 10,  em: 2.60 },
    { e: 20,  em: 5.10 },
    { e: 30,  em: 7.60 },
    { e: 40,  em: 10.10 },
    { e: 50,  em: 12.60 },
    { e: 60,  em: 15.10 },
    { e: 70,  em: 17.60 },
    { e: 80,  em: 20.10 },
    { e: 90,  em: 22.60 },
    { e: 100, em: 27.78 },
  ];

  it.each(published)('EM at $e efforts/min → $em', ({ e, em }) => {
    expect(calcEM(e)).toBeCloseTo(em, 1);
  });

  it('EM at zero efforts returns 0.10', () => {
    expect(calcEM(0)).toBe(0.10);
  });

  it('EM is monotonically increasing', () => {
    let prev = calcEM(0);
    for (let e = 5; e <= 100; e += 5) {
      const curr = calcEM(e);
      expect(curr).toBeGreaterThan(prev);
      prev = curr;
    }
  });
});

describe('RSI — DM continuous equation (Eq. 4) vs published Table A3', () => {
  // Input: seconds per exertion
  // Published anchor points:
  //   D:  0    10    20    30    40    50    60    70    80    90    100
  //   DM: 0.45 3.55  6.65  9.75  12.85 15.95 19.05 22.00 24.56 26.82 28.84
  const published = [
    { d: 0,   dm: 0.45 },
    { d: 10,  dm: 3.55 },
    { d: 20,  dm: 6.65 },
    { d: 30,  dm: 9.75 },
    { d: 40,  dm: 12.85 },
    { d: 50,  dm: 15.95 },
    { d: 60,  dm: 19.05 },
    { d: 70,  dm: 22.00 },
    { d: 80,  dm: 24.56 },
    { d: 90,  dm: 26.82 },
    { d: 100, dm: 28.84 },
  ];

  it.each(published)('DM at $d sec → $dm', ({ d, dm }) => {
    expect(calcDM(d)).toBeCloseTo(dm, 1);
  });

  it('DM at zero duration returns 0.45', () => {
    expect(calcDM(0)).toBe(0.45);
  });

  it('DM is monotonically increasing', () => {
    let prev = calcDM(0);
    for (let d = 5; d <= 100; d += 5) {
      const curr = calcDM(d);
      expect(curr).toBeGreaterThan(prev);
      prev = curr;
    }
  });
});

describe('RSI — PM continuous equation (Eq. 5) vs published Tables A4a/A4b', () => {
  // PM flexion anchor points:
  //   P:  0    10    20    30    40    50    60    70    80    90
  //   PM: 1.00 1.11  1.24  1.37  1.52  1.68  1.86  2.05  2.27  2.50
  const flexionPoints = [
    { p: 0,  pm: 1.00 },
    { p: 10, pm: 1.11 },
    { p: 20, pm: 1.24 },
    { p: 30, pm: 1.37 },
    { p: 40, pm: 1.52 },
    { p: 50, pm: 1.68 },
    { p: 60, pm: 1.86 },
    { p: 70, pm: 2.05 },
    { p: 80, pm: 2.27 },
    { p: 90, pm: 2.50 },
  ];

  it.each(flexionPoints)('PM flexion at $p° → $pm', ({ p, pm }) => {
    expect(calcPM(p, 'flexion')).toBeCloseTo(pm, 1);
  });

  // PM extension anchor points:
  //   P:  0    10    20    30    40    50    60    70    80    90
  //   PM: 1.00 1.00  1.00  1.00  1.03  1.11  1.25  1.45  1.70  2.01
  const extensionPoints = [
    { p: 0,  pm: 1.00 },
    { p: 10, pm: 1.00 },
    { p: 20, pm: 1.00 },
    { p: 30, pm: 1.00 },
    { p: 40, pm: 1.03 },
    { p: 50, pm: 1.11 },
    { p: 60, pm: 1.25 },
    { p: 70, pm: 1.45 },
    { p: 80, pm: 1.70 },
    { p: 90, pm: 2.01 },
  ];

  it.each(extensionPoints)('PM extension at $p° → $pm', ({ p, pm }) => {
    expect(calcPM(p, 'extension')).toBeCloseTo(pm, 1);
  });

  it('extension ≤ 30° always returns 1.0', () => {
    for (let p = 0; p <= 30; p += 5) {
      expect(calcPM(p, 'extension')).toBe(1.0);
    }
  });

  it('flexion PM > extension PM at same angle for angles > 0°', () => {
    for (const a of [10, 30, 50, 70, 90]) {
      expect(calcPM(a, 'flexion')).toBeGreaterThan(calcPM(a, 'extension'));
    }
  });
});

describe('RSI — HM continuous equation (Eq. 6) vs published Table A5', () => {
  // Input: hours per day
  // Published anchor points:
  //   H:  0    1     2     3     4     5     6     7     8     9     10    11    12
  //   HM: 0.20 0.52  0.62  0.70  0.77  0.83  0.89  0.95  1.00  1.05  1.10  1.15  1.20
  const published = [
    { h: 0,  hm: 0.20 },
    { h: 1,  hm: 0.52 },
    { h: 2,  hm: 0.62 },
    { h: 3,  hm: 0.70 },
    { h: 4,  hm: 0.77 },
    { h: 5,  hm: 0.83 },
    { h: 6,  hm: 0.89 },
    { h: 7,  hm: 0.95 },
    { h: 8,  hm: 1.00 },
    { h: 9,  hm: 1.05 },
    { h: 10, hm: 1.10 },
    { h: 11, hm: 1.15 },
    { h: 12, hm: 1.20 },
  ];

  it.each(published)('HM at $h hrs → $hm', ({ h, hm }) => {
    expect(calcHM(h)).toBeCloseTo(hm, 1);
  });

  it('HM at very small hours returns 0.20', () => {
    expect(calcHM(0.01)).toBe(0.20);
  });

  it('HM is monotonically increasing for H > 0.05', () => {
    let prev = calcHM(0.1);
    for (let h = 0.5; h <= 12; h += 0.5) {
      const curr = calcHM(h);
      expect(curr).toBeGreaterThan(prev);
      prev = curr;
    }
  });
});

describe('calcRevisedSI — full RSI calculation', () => {
  it('RSI = IM × EM × DM × PM × HM (manual verification)', () => {
    const inputs: RsiInputs = {
      intensityBorg: 5, effortsPerMinute: 20, durationPerExertion: 10,
      wristAngle: 30, wristDirection: 'flexion', hoursPerDay: 8,
    };
    const r = calcRevisedSI(inputs);
    // Verify product of individual multipliers
    const manualRsi = r.multipliers.IM * r.multipliers.EM * r.multipliers.DM *
                      r.multipliers.PM * r.multipliers.HM;
    expect(r.rsi).toBeCloseTo(manualRsi, 1);
  });

  it('low exposure → safe (RSI ≤ 10)', () => {
    const inputs: RsiInputs = {
      intensityBorg: 1, effortsPerMinute: 5, durationPerExertion: 3,
      wristAngle: 10, wristDirection: 'flexion', hoursPerDay: 4,
    };
    const r = calcRevisedSI(inputs);
    expect(r.risk).toBe('safe');
    expect(r.rsi).toBeLessThanOrEqual(10);
  });

  it('high exposure → hazardous (RSI > 10)', () => {
    const inputs: RsiInputs = {
      intensityBorg: 6, effortsPerMinute: 30, durationPerExertion: 20,
      wristAngle: 40, wristDirection: 'flexion', hoursPerDay: 8,
    };
    const r = calcRevisedSI(inputs);
    expect(r.risk).toBe('hazardous');
    expect(r.rsi).toBeGreaterThan(10);
  });

  it('extension posture yields lower RSI than flexion at same angle', () => {
    const flexInputs: RsiInputs = {
      intensityBorg: 3, effortsPerMinute: 10, durationPerExertion: 10,
      wristAngle: 50, wristDirection: 'flexion', hoursPerDay: 8,
    };
    const extInputs: RsiInputs = { ...flexInputs, wristDirection: 'extension' };
    const flexR = calcRevisedSI(flexInputs);
    const extR = calcRevisedSI(extInputs);
    expect(flexR.rsi).toBeGreaterThan(extR.rsi);
  });

  it('zero intensity → IM = 0.40 → low RSI', () => {
    const inputs: RsiInputs = {
      intensityBorg: 0, effortsPerMinute: 10, durationPerExertion: 10,
      wristAngle: 20, wristDirection: 'flexion', hoursPerDay: 8,
    };
    const r = calcRevisedSI(inputs);
    expect(r.multipliers.IM).toBe(0.40);
    expect(r.rsi).toBeLessThan(10);
    expect(r.risk).toBe('safe');
  });

  it('all multipliers returned and match published values at standard inputs', () => {
    // Borg 5 → I=0.5, 20 eff/min, 10 sec, 30° flexion, 8 hr
    const inputs: RsiInputs = {
      intensityBorg: 5, effortsPerMinute: 20, durationPerExertion: 10,
      wristAngle: 30, wristDirection: 'flexion', hoursPerDay: 8,
    };
    const r = calcRevisedSI(inputs);
    // Published values from Tables A1–A5:
    expect(r.multipliers.IM).toBeCloseTo(6.70, 1);  // Table A1, Borg 5
    expect(r.multipliers.EM).toBeCloseTo(5.10, 1);  // Table A2, 20 eff/min
    expect(r.multipliers.DM).toBeCloseTo(3.55, 1);  // Table A3, 10 sec
    expect(r.multipliers.PM).toBeCloseTo(1.37, 1);  // Table A4a, 30° flexion
    expect(r.multipliers.HM).toBeCloseTo(1.00, 1);  // Table A5, 8 hrs
  });

  it('inputs echoed in result', () => {
    const inputs: RsiInputs = {
      intensityBorg: 7, effortsPerMinute: 40, durationPerExertion: 30,
      wristAngle: 60, wristDirection: 'extension', hoursPerDay: 10,
    };
    const r = calcRevisedSI(inputs);
    expect(r.inputs).toEqual(inputs);
  });
});

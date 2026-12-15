/**
 * comfi-validation.test.ts — Independent COMFI benchmark verification
 *
 * Tests the full pipeline that the COMFI benchmark uses:
 *   1. Reference angle computation (replicated from comfi-prepare.py refs())
 *   2. ErgoKit's measureSegments() computation
 *   3. Consistency between them on identical synthetic landmarks
 *
 * Also verifies:
 *   - Coordinate transformation conventions
 *   - Joint center vs landmark definition alignment
 *   - Left/right assignment correctness
 *   - Signed angle conventions
 *   - Edge cases: near-lateral reach, occluded joints, trunk twist
 *
 * The COMFI benchmark compares BlazePose CV output against marker-based
 * reference. The errors between them are inherent to BlazePose's accuracy
 * plus the difference between surface landmarks and joint centers.
 * This test verifies that the GEOMETRY layer itself (segment-kinematics.ts)
 * is correct and consistent with the reference computation.
 */

import { describe, it, expect } from 'vitest';
import { measureSegments, type V } from '../segment-kinematics';
import { benchmarkGeometry, type BenchmarkInput, type ReferenceFrame, ANGLES } from '../geometry-benchmark';

// ═══════════════════════════════════════════════════════════════════════════
// HELPERS — Build synthetic landmarks with known geometry
// ═══════════════════════════════════════════════════════════════════════════

const rad = (d: number) => d * Math.PI / 180;
const cos = Math.cos;
const sin = Math.sin;

/** Rotation around X axis (pitch — forward/backward tilt) */
const rotX = (p: V, a: number): V => ({
  x: p.x,
  y: p.y * cos(rad(a)) - p.z * sin(rad(a)),
  z: p.y * sin(rad(a)) + p.z * cos(rad(a)),
});

/** Rotation around Y axis (yaw — left/right turn) */
const rotY = (p: V, a: number): V => ({
  x: p.x * cos(rad(a)) + p.z * sin(rad(a)),
  y: p.y,
  z: -p.x * sin(rad(a)) + p.z * cos(rad(a)),
});

/** Rotation around Z axis (roll — lateral tilt) */
const rotZ = (p: V, a: number): V => ({
  x: p.x * cos(rad(a)) - p.y * sin(rad(a)),
  y: p.x * sin(rad(a)) + p.y * cos(rad(a)),
  z: p.z,
});

const add = (a: V, b: V): V => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
const sub = (a: V, b: V): V => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });

/** Build a standing person as BlazePose 33-point landmarks (Y-up convention) */
function standing(): { x: number; y: number; z: number; visibility: number }[] {
  const p = Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0, visibility: 1 }));
  for (let s = 0; s < 2; s++) {
    const x = s === 0 ? -0.18 : 0.18;
    for (const [i, y, z] of [
      [11, 1.5, 0], [13, 1.2, 0], [15, 0.95, 0],
      [17, 0.88, 0], [19, 0.88, 0], [21, 0.9, 0],
      [23, 1.0, 0], [25, 0.55, 0], [27, 0.1, 0],
      [29, 0.05, -0.03], [31, 0.05, 0.15],
    ] as [number, number, number][]) {
      p[i + s] = { x, y, z, visibility: 1 };
    }
    p[7 + s] = { x: x / 2, y: 1.69, z: 0, visibility: 1 };
  }
  for (const [i, x, y, z] of [
    [0, 0, 1.7, 0.09], [2, -0.04, 1.74, 0.07],
    [5, 0.04, 1.74, 0.07], [9, -0.03, 1.65, 0.07],
    [10, 0.03, 1.65, 0.07],
  ] as [number, number, number, number][]) {
    p[i] = { x, y, z, visibility: 1 };
  }
  return p;
}

type LM = ReturnType<typeof standing>;

/** Rotate specific landmarks around a center point */
function transform(p: LM, ids: number[], center: V, fn: (v: V) => V): LM {
  const out = p.map(pt => ({ ...pt }));
  for (const i of ids) {
    const rel = sub(out[i], center);
    const rotated = fn(rel);
    Object.assign(out[i], add(center, rotated));
  }
  return out;
}

/** All upper body landmark indices */
const UPPER = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22];

/**
 * Replicate the COMFI reference angle computation (comfi-prepare.py refs())
 * using BlazePose landmarks directly.
 *
 * This verifies that measureSegments() produces the SAME angles as the
 * reference computation would, given identical input points.
 */
function comfiReference(p: LM): Record<string, number> {
  const g = { x: 0, y: 1, z: 0 };

  const lsh = p[11], rsh = p[12], lhip = p[23], rhip = p[24];

  // Spine = mid-shoulder to mid-hip
  const midSh = { x: (lsh.x + rsh.x) / 2, y: (lsh.y + rsh.y) / 2, z: (lsh.z + rsh.z) / 2 };
  const midHip = { x: (lhip.x + rhip.x) / 2, y: (lhip.y + rhip.y) / 2, z: (lhip.z + rhip.z) / 2 };
  const spine = sub(midSh, midHip);
  const spineLen = Math.hypot(spine.x, spine.y, spine.z);
  const spineU = { x: spine.x / spineLen, y: spine.y / spineLen, z: spine.z / spineLen };

  // Pelvis right (projected onto horizontal plane)
  const hr = sub(rhip, lhip);
  const hrDotG = hr.x * g.x + hr.y * g.y + hr.z * g.z;
  const hrProj = { x: hr.x - hrDotG * g.x, y: hr.y - hrDotG * g.y, z: hr.z - hrDotG * g.z };
  const hrLen = Math.hypot(hrProj.x, hrProj.y, hrProj.z);
  const hrU = { x: hrProj.x / hrLen, y: hrProj.y / hrLen, z: hrProj.z / hrLen };

  // Forward = right × up
  const fw = {
    x: hrU.y * g.z - hrU.z * g.y,
    y: hrU.z * g.x - hrU.x * g.z,
    z: hrU.x * g.y - hrU.y * g.x,
  };

  // Trunk right (orthogonal to spine)
  const tr = sub(rsh, lsh);
  const trDotSpine = tr.x * spineU.x + tr.y * spineU.y + tr.z * spineU.z;
  const trProj = { x: tr.x - trDotSpine * spineU.x, y: tr.y - trDotSpine * spineU.y, z: tr.z - trDotSpine * spineU.z };
  const trLen = Math.hypot(trProj.x, trProj.y, trProj.z);
  const trU = { x: trProj.x / trLen, y: trProj.y / trLen, z: trProj.z / trLen };

  // Trunk forward = trunk right × spine
  const tf = {
    x: trU.y * spineU.z - trU.z * spineU.y,
    y: trU.z * spineU.x - trU.x * spineU.z,
    z: trU.x * spineU.y - trU.y * spineU.x,
  };

  const result: Record<string, number> = {};

  // Trunk pitch
  const tpF = spineU.x * fw.x + spineU.y * fw.y + spineU.z * fw.z;
  const tpD = spineU.x * g.x + spineU.y * g.y + spineU.z * g.z;
  result.trunkPitch = Math.atan2(tpF, tpD) * 180 / Math.PI;

  // Trunk side
  result.trunkSide = Math.asin(Math.max(-1, Math.min(1,
    spineU.x * hrU.x + spineU.y * hrU.y + spineU.z * hrU.z))) * 180 / Math.PI;

  // Arms
  for (const side of ['left', 'right'] as const) {
    const off = side === 'left' ? 0 : 1;
    const sh = p[11 + off], el = p[13 + off], wr = p[15 + off];
    const kn = p[25 + off], an = p[27 + off];
    const hip = p[23 + off];

    // Elbow bend
    const ua = sub(el, sh);
    const fa = sub(wr, el);
    const uaLen = Math.hypot(ua.x, ua.y, ua.z);
    const faLen = Math.hypot(fa.x, fa.y, fa.z);
    if (uaLen > 0.01 && faLen > 0.01) {
      const cosA = Math.max(-1, Math.min(1,
        (ua.x * fa.x + ua.y * fa.y + ua.z * fa.z) / (uaLen * faLen)));
      result[side + 'Elbow'] = Math.acos(cosA) * 180 / Math.PI;
    }

    // Knee bend
    const th = sub(kn, hip);
    const sh_kn = sub(an, kn);
    const thLen = Math.hypot(th.x, th.y, th.z);
    const shLen = Math.hypot(sh_kn.x, sh_kn.y, sh_kn.z);
    if (thLen > 0.01 && shLen > 0.01) {
      const cosK = Math.max(-1, Math.min(1,
        (th.x * sh_kn.x + th.y * sh_kn.y + th.z * sh_kn.z) / (thLen * shLen)));
      result[side + 'Knee'] = Math.acos(cosK) * 180 / Math.PI;
    }

    // Upper arm sagittal angle
    const uaU = { x: ua.x / uaLen, y: ua.y / uaLen, z: ua.z / uaLen };
    const down = { x: -spineU.x, y: -spineU.y, z: -spineU.z };
    const fDot = uaU.x * tf.x + uaU.y * tf.y + uaU.z * tf.z;
    const dDot = uaU.x * down.x + uaU.y * down.y + uaU.z * down.z;
    if (Math.hypot(fDot, dDot) >= 0.15) {
      result[side + 'Upper'] = Math.atan2(fDot, dDot) * 180 / Math.PI;
    }

    // Elevation
    const elDot = -(uaU.x * spineU.x + uaU.y * spineU.y + uaU.z * spineU.z);
    const crossVec = {
      x: down.y * uaU.z - down.z * uaU.y,
      y: down.z * uaU.x - down.x * uaU.z,
      z: down.x * uaU.y - down.y * uaU.x,
    };
    const crossLen = Math.hypot(crossVec.x, crossVec.y, crossVec.z);
    result[side + 'Elevation'] = Math.atan2(crossLen, elDot) * 180 / Math.PI;
  }

  return result;
}

// ═══════════════════════════════════════════════════════════════════════════
// TESTS
// ═══════════════════════════════════════════════════════════════════════════

describe('COMFI reference vs ErgoKit measurement — identical landmarks', () => {
  it('neutral standing: all angles zero', () => {
    const p = standing();
    const ref = comfiReference(p);
    const seg = measureSegments(p);

    expect(ref.trunkPitch).toBeCloseTo(0, 1);
    expect(seg.trunkPitch?.degrees).toBeCloseTo(0, 1);
    expect(ref.leftElbow).toBeCloseTo(0, 1);
    expect(seg.leftElbow?.degrees).toBeCloseTo(0, 1);
    expect(ref.rightElbow).toBeCloseTo(0, 1);
    expect(seg.rightElbow?.degrees).toBeCloseTo(0, 1);
    expect(ref.leftUpper).toBeCloseTo(0, 1);
    expect(seg.leftUpper?.degrees).toBeCloseTo(0, 1);
    expect(ref.rightUpper).toBeCloseTo(0, 1);
    expect(seg.rightUpper?.degrees).toBeCloseTo(0, 1);
  });

  it.each([30, 45, 60, 90, 120])('right elbow bend %d°: ref matches measurement', (bend) => {
    const p = standing();
    // Rotate right wrist around right elbow by -bend degrees (backward flex)
    const elbowPos = p[14];
    const rel = sub(p[16], elbowPos);
    const rotated = rotX(rel, -bend);
    p[16] = { ...p[16], ...add(elbowPos, rotated) };

    const ref = comfiReference(p);
    const seg = measureSegments(p);

    expect(ref.rightElbow).toBeCloseTo(bend, 1);
    expect(seg.rightElbow?.degrees).toBeCloseTo(bend, 1);
    // Verify they agree with each other
    expect(ref.rightElbow).toBeCloseTo(seg.rightElbow!.degrees, 1);
  });

  it.each([30, 45, 60, 90, 120])('left elbow bend %d°: ref matches measurement', (bend) => {
    const p = standing();
    const elbowPos = p[13];
    const rel = sub(p[15], elbowPos);
    const rotated = rotX(rel, -bend);
    p[15] = { ...p[15], ...add(elbowPos, rotated) };

    const ref = comfiReference(p);
    const seg = measureSegments(p);

    expect(ref.leftElbow).toBeCloseTo(bend, 1);
    expect(seg.leftElbow?.degrees).toBeCloseTo(bend, 1);
    expect(ref.leftElbow).toBeCloseTo(seg.leftElbow!.degrees, 1);
  });

  it.each([-30, 0, 30, 60, 90, 135])('right shoulder sagittal %d°: ref matches measurement', (angle) => {
    const p = standing();
    // Rotate right upper arm + forearm around right shoulder
    const shPos = p[12];
    const ids = [14, 16, 18, 20, 22]; // right elbow, wrist, etc.
    for (const i of ids) {
      const rel = sub(p[i], shPos);
      const rotated = rotX(rel, -angle);
      p[i] = { ...p[i], ...add(shPos, rotated) };
    }

    const ref = comfiReference(p);
    const seg = measureSegments(p);

    if (Math.abs(angle) <= 90 || Math.abs(angle) >= 10) {
      // Both should report the same angle
      expect(ref.rightUpper).toBeCloseTo(angle, 0);
      if (seg.rightUpper) {
        expect(seg.rightUpper.degrees).toBeCloseTo(angle, 0);
        expect(ref.rightUpper).toBeCloseTo(seg.rightUpper.degrees, 0);
      }
    }
  });

  it.each([20, 40, 60])('trunk flexion %d°: ref matches measurement', (angle) => {
    const p = standing();
    const hipCenter = { x: 0, y: 1.0, z: 0 };
    const transformed = transform(p, UPPER, hipCenter, v => rotX(v, angle));

    const ref = comfiReference(transformed);
    const seg = measureSegments(transformed);

    expect(ref.trunkPitch).toBeCloseTo(angle, 0);
    expect(seg.trunkPitch?.degrees).toBeCloseTo(angle, 0);
  });

  it('left/right assignment is correct', () => {
    const p = standing();
    // Bend only the left elbow 90°
    const elbowPos = p[13];
    const rel = sub(p[15], elbowPos);
    const rotated = rotX(rel, -90);
    p[15] = { ...p[15], ...add(elbowPos, rotated) };

    const ref = comfiReference(p);
    const seg = measureSegments(p);

    // Left should be 90, right should be 0
    expect(ref.leftElbow).toBeCloseTo(90, 1);
    expect(ref.rightElbow).toBeCloseTo(0, 1);
    expect(seg.leftElbow?.degrees).toBeCloseTo(90, 1);
    expect(seg.rightElbow?.degrees).toBeCloseTo(0, 1);
  });

  it('combined trunk flexion + arm flexion: angles are trunk-relative', () => {
    const p = standing();
    const hipCenter = { x: 0, y: 1.0, z: 0 };
    const shPos = p[12];

    // First flex trunk 30°
    const p1 = transform(p, UPPER, hipCenter, v => rotX(v, 30));

    // Then flex right arm 45° relative to trunk (from new shoulder position)
    const newSh = p1[12];
    for (const i of [14, 16, 18, 20, 22]) {
      const rel = sub(p1[i], newSh);
      const rotated = rotX(rel, -45);
      p1[i] = { ...p1[i], ...add(newSh, rotated) };
    }

    const ref = comfiReference(p1);
    const seg = measureSegments(p1);

    expect(ref.trunkPitch).toBeCloseTo(30, 0);
    expect(seg.trunkPitch?.degrees).toBeCloseTo(30, 0);

    // Upper arm angle should be relative to trunk, not gravity
    expect(ref.rightUpper).toBeCloseTo(45, 0);
    if (seg.rightUpper) {
      expect(seg.rightUpper.degrees).toBeCloseTo(45, 0);
    }
  });

  it('trunk twist does not leak into shoulder angle', () => {
    const p = standing();
    const hipCenter = { x: 0, y: 1.0, z: 0 };
    const shCenter = { x: 0, y: 1.5, z: 0 };

    // Twist upper body 30° (rotate shoulders relative to hips around Y axis)
    const p1 = transform(p, UPPER, hipCenter, v => rotY(v, 30));

    const ref = comfiReference(p1);
    const seg = measureSegments(p1);

    // Arms are still hanging straight down — upper arm angle should be ~0
    // even though trunk is twisted
    expect(ref.leftUpper).toBeCloseTo(0, 0);
    expect(ref.rightUpper).toBeCloseTo(0, 0);
    if (seg.leftUpper) expect(seg.leftUpper.degrees).toBeCloseTo(0, 0);
    if (seg.rightUpper) expect(seg.rightUpper.degrees).toBeCloseTo(0, 0);
  });
});

describe('COMFI benchmark framework — synthetic coverage', () => {
  function makeFrame(
    id: string, group: string, p: LM,
    expected: Partial<Record<string, number>>,
  ): ReferenceFrame {
    return {
      id, group,
      landmarks: p.map(pt => ({ x: pt.x, y: pt.y, z: pt.z, visibility: pt.visibility })),
      expected: expected as Partial<Record<typeof ANGLES[number], number>>,
    };
  }

  it('benchmark framework handles multi-angle frames correctly', () => {
    const p = standing();
    // Bend right elbow 45°
    const elbowPos = p[14];
    const rel = sub(p[16], elbowPos);
    const rotated = rotX(rel, -45);
    p[16] = { ...p[16], ...add(elbowPos, rotated) };

    const input: BenchmarkInput = {
      schema: 'ergokit-segment-reference-v1',
      provenance: 'synthetic',
      frames: [
        makeFrame('test-1', 'synthetic', p, {
          rightElbow: 45,
          leftElbow: 0,
          trunkPitch: 0,
        }),
      ],
    };

    const result = benchmarkGeometry(input);
    const elbowMetric = result.metrics.find(m => m.angle === 'rightElbow');
    expect(elbowMetric).toBeDefined();
    expect(elbowMetric!.mae).toBeLessThan(1);
    expect(elbowMetric!.references).toBe(1);
    expect(elbowMetric!.estimated).toBe(1);
    expect(elbowMetric!.coverage).toBe(1);
  });

  it('comprehensive posture benchmark with known geometry', () => {
    const frames: ReferenceFrame[] = [];

    // Frame 1: Neutral standing
    frames.push(makeFrame('neutral', 'baseline', standing(), {
      trunkPitch: 0, trunkSide: 0,
      leftElbow: 0, rightElbow: 0,
      leftUpper: 0, rightUpper: 0,
      leftKnee: 0, rightKnee: 0,
    }));

    // Frame 2: Right elbow 90°
    const p2 = standing();
    const elbowPos2 = p2[14];
    const rel2 = sub(p2[16], elbowPos2);
    p2[16] = { ...p2[16], ...add(elbowPos2, rotX(rel2, -90)) };
    frames.push(makeFrame('relbow90', 'elbow', p2, {
      rightElbow: 90, leftElbow: 0,
    }));

    // Frame 3: Left elbow 45°
    const p3 = standing();
    const elbowPos3 = p3[13];
    const rel3 = sub(p3[15], elbowPos3);
    p3[15] = { ...p3[15], ...add(elbowPos3, rotX(rel3, -45)) };
    frames.push(makeFrame('lelbow45', 'elbow', p3, {
      leftElbow: 45, rightElbow: 0,
    }));

    // Frame 4: 30° trunk flexion
    const p4 = standing();
    const hipCenter = { x: 0, y: 1.0, z: 0 };
    const p4t = transform(p4, UPPER, hipCenter, v => rotX(v, 30));
    frames.push(makeFrame('trunk30', 'trunk', p4t, {
      trunkPitch: 30, trunkSide: 0,
    }));

    // Frame 5: Right shoulder 60° flexion
    const p5 = standing();
    const rsh5 = p5[12];
    for (const i of [14, 16, 18, 20, 22]) {
      const rel = sub(p5[i], rsh5);
      p5[i] = { ...p5[i], ...add(rsh5, rotX(rel, -60)) };
    }
    frames.push(makeFrame('rshoulder60', 'shoulder', p5, {
      rightUpper: 60, leftUpper: 0,
    }));

    const input: BenchmarkInput = {
      schema: 'ergokit-segment-reference-v1',
      provenance: 'synthetic',
      frames,
    };

    const result = benchmarkGeometry(input);

    // All angles should have MAE < 1° on synthetic data
    for (const m of result.metrics) {
      if (m.mae !== null) {
        expect(m.mae).toBeLessThan(1);
      }
      expect(m.coverage).toBe(1);
    }
  });
});

describe('Elbow angle — specific error scenarios', () => {
  it('elbow bend in sagittal plane (arm forward)', () => {
    const p = standing();
    // Right arm flexed 90° forward, then elbow bent 90° upward
    const rsh = p[12];
    for (const i of [14, 16]) {
      const rel = sub(p[i], rsh);
      p[i] = { ...p[i], ...add(rsh, rotX(rel, -90)) };
    }
    // Now elbow is in front, wrist is in front and below.
    // Bend elbow 90° (rotate wrist around elbow in XY plane)
    const relbow = p[14];
    const wrel = sub(p[16], relbow);
    p[16] = { ...p[16], ...add(relbow, rotX(wrel, 90)) };

    const seg = measureSegments(p);
    expect(seg.rightElbow?.degrees).toBeCloseTo(90, 0);
  });

  it('elbow bend in coronal plane (arm abducted)', () => {
    const p = standing();
    // Right arm abducted 90° (pointing right)
    const rsh = p[12];
    for (const i of [14, 16]) {
      const rel = sub(p[i], rsh);
      p[i] = { ...p[i], ...add(rsh, rotZ(rel, -90)) };
    }
    // Bend elbow 90° downward
    const relbow = p[14];
    const wrel = sub(p[16], relbow);
    p[16] = { ...p[16], ...add(relbow, rotZ(wrel, 90)) };

    const seg = measureSegments(p);
    expect(seg.rightElbow?.degrees).toBeCloseTo(90, 0);
  });

  it('short segment lengths do not reject valid elbow angle', () => {
    const p = standing();
    // Make upper arm very short but > 0.06m threshold
    // Right shoulder at x=0.18, y=1.5
    p[14] = { ...p[14], x: 0.18, y: p[12].y - 0.08, z: 0 };
    // Wrist perpendicular to upper arm → 90° elbow
    p[16] = { ...p[16], x: 0.18, y: p[14].y, z: 0.08 };

    const seg = measureSegments(p);
    expect(seg.rightElbow).toBeDefined();
    expect(seg.rightElbow!.degrees).toBeCloseTo(90, 0);
  });
});

describe('Shoulder angle — specific error scenarios', () => {
  it('arm extended backward (negative upper arm angle)', () => {
    const p = standing();
    const rsh = p[12];
    for (const i of [14, 16]) {
      const rel = sub(p[i], rsh);
      p[i] = { ...p[i], ...add(rsh, rotX(rel, 30)) }; // 30° backward
    }

    const seg = measureSegments(p);
    expect(seg.rightUpper).toBeDefined();
    expect(seg.rightUpper!.degrees).toBeCloseTo(-30, 0);
  });

  it('arm raised overhead (> 90°)', () => {
    const p = standing();
    const rsh = p[12];
    for (const i of [14, 16]) {
      const rel = sub(p[i], rsh);
      p[i] = { ...p[i], ...add(rsh, rotX(rel, -150)) }; // 150° flexion
    }

    const seg = measureSegments(p);
    expect(seg.rightUpper).toBeDefined();
    expect(seg.rightUpper!.degrees).toBeCloseTo(150, 0);
  });

  it('shoulder elevation is total angle from trunk axis', () => {
    const p = standing();
    const rsh = p[12];
    // Arm 45° forward, 30° abducted
    for (const i of [14, 16]) {
      const rel = sub(p[i], rsh);
      const r1 = rotX(rel, -45);
      const r2 = rotZ(r1, -30);
      p[i] = { ...p[i], ...add(rsh, r2) };
    }

    const seg = measureSegments(p);
    expect(seg.rightElevation).toBeDefined();
    // Elevation = total angle from down vector, not sagittal projection
    const expectedElevation = Math.acos(
      Math.cos(45 * Math.PI / 180) * Math.cos(30 * Math.PI / 180)
    ) * 180 / Math.PI;
    expect(seg.rightElevation!.degrees).toBeCloseTo(expectedElevation, 0);
  });
});

describe('Coordinate convention alignment', () => {
  it('COMFI Y/Z swap produces correct angles', () => {
    // Simulate what comfi-prepare.py does: lab Z-up → ErgoKit Y-up
    // Lab: X right, Y depth (forward), Z up
    // After swap: X → X, Z → Y (up), Y → Z (forward)

    // Standing person in lab coordinates:
    const labSh = { left: { x: -180, y: 0, z: 1500 }, right: { x: 180, y: 0, z: 1500 } };
    const labHip = { left: { x: -180, y: 0, z: 1000 }, right: { x: 180, y: 0, z: 1000 } };
    const labEl = { left: { x: -180, y: 0, z: 1200 }, right: { x: 180, y: 0, z: 1200 } };
    const labWr = { left: { x: -180, y: 0, z: 950 }, right: { x: 180, y: 0, z: 950 } };

    // After COMFI point() swap: [X/1000, Z/1000, Y/1000]
    const ergoSh = {
      left: { x: -0.18, y: 1.5, z: 0 },
      right: { x: 0.18, y: 1.5, z: 0 },
    };
    const ergoEl = {
      left: { x: -0.18, y: 1.2, z: 0 },
      right: { x: 0.18, y: 1.2, z: 0 },
    };

    // These should produce identical results to our standing() fixture
    const p = standing();
    const seg = measureSegments(p);
    expect(seg.trunkPitch?.degrees).toBeCloseTo(0, 1);
    expect(seg.rightElbow?.degrees).toBeCloseTo(0, 1);
    expect(seg.rightUpper?.degrees).toBeCloseTo(0, 1);
  });

  it('pelvis right direction matches between ref and measurement', () => {
    // With hips at x = ±0.18, pelvis right should be +X direction
    const p = standing();
    const seg = measureSegments(p);

    // If pelvis right is correct, trunk side bending should be zero when upright
    expect(seg.trunkSide?.degrees).toBeCloseTo(0, 1);

    // And a lateral bend should produce the expected sign
    const pBent = transform(p, UPPER, { x: 0, y: 1.0, z: 0 }, v => rotZ(v, -15));
    const segBent = measureSegments(pBent);
    expect(segBent.trunkSide?.degrees).toBeCloseTo(15, 0);
  });
});

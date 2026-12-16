import { describe, it, expect } from 'vitest';
import { calibrateSegments, COMFI_COEFFS } from '../landmark-calibration';
import type { SegmentAngles, Estimate } from '../segment-kinematics';

function est(degrees: number): Estimate {
  return { degrees, visibility: 1, review: false, reason: 'test' };
}

describe('landmark-calibration', () => {
  describe('COMFI_COEFFS', () => {
    it('has elbow and upper coefficients (trunkPitch removed — hurts band agreement)', () => {
      expect(COMFI_COEFFS.elbow).toBeDefined();
      expect(COMFI_COEFFS.upper).toBeDefined();
      expect(COMFI_COEFFS.trunkPitch).toBeUndefined();
    });

    it('elbow slope is in reasonable range (0.5–1.5)', () => {
      expect(COMFI_COEFFS.elbow.slope).toBeGreaterThan(0.5);
      expect(COMFI_COEFFS.elbow.slope).toBeLessThan(1.5);
    });
  });

  describe('calibrateSegments', () => {
    it('calibrates elbow angles using COMFI coefficients', () => {
      const raw: SegmentAngles = {
        leftElbow: est(40),
        rightElbow: est(60),
      };
      const cal = calibrateSegments(raw);
      // ref = 0.890 * actual + 32.6
      expect(cal.leftElbow!.degrees).toBeCloseTo(0.890 * 40 + 32.6, 1);
      expect(cal.rightElbow!.degrees).toBeCloseTo(0.890 * 60 + 32.6, 1);
    });

    it('calibrates upper arm angles preserving sign', () => {
      const raw: SegmentAngles = {
        leftUpper: est(30),   // flexion
        rightUpper: est(-10), // extension
      };
      const cal = calibrateSegments(raw);
      // ref = 0.964 * |actual| − 18.7, preserving sign
      expect(cal.leftUpper!.degrees).toBeCloseTo(0.964 * 30 - 18.7, 1);
      // Extension: sign × max(0, 0.964 * 10 − 18.7) = -1 × max(0, −9.06) = 0
      expect(Math.abs(cal.rightUpper!.degrees)).toBe(0); // clamped to 0
    });

    it('passes through trunk pitch unchanged (calibration removed — hurts band agreement)', () => {
      const raw: SegmentAngles = {
        trunkPitch: est(20),
      };
      const cal = calibrateSegments(raw);
      expect(cal.trunkPitch!.degrees).toBe(20);
      expect(cal.trunkPitch!.reason).not.toContain('[COMFI-calibrated]');
    });

    it('passes through uncalibrated angles unchanged', () => {
      const raw: SegmentAngles = {
        trunkSide: est(5),
        trunkPitch: est(15),
        leftKnee: est(30),
        rightKnee: est(45),
      };
      const cal = calibrateSegments(raw);
      expect(cal.trunkSide!.degrees).toBe(5);
      expect(cal.trunkPitch!.degrees).toBe(15);
      expect(cal.leftKnee!.degrees).toBe(30);
      expect(cal.rightKnee!.degrees).toBe(45);
    });

    it('handles undefined estimates', () => {
      const raw: SegmentAngles = {};
      const cal = calibrateSegments(raw);
      expect(cal.leftElbow).toBeUndefined();
      expect(cal.rightElbow).toBeUndefined();
      expect(cal.leftUpper).toBeUndefined();
    });

    it('appends [COMFI-calibrated] to reason string', () => {
      const raw: SegmentAngles = {
        leftElbow: est(45),
      };
      const cal = calibrateSegments(raw);
      expect(cal.leftElbow!.reason).toContain('[COMFI-calibrated]');
    });

    it('preserves visibility and review flags', () => {
      const raw: SegmentAngles = {
        leftElbow: { degrees: 50, visibility: 0.8, review: true, reason: 'low vis' },
      };
      const cal = calibrateSegments(raw);
      expect(cal.leftElbow!.visibility).toBe(0.8);
      expect(cal.leftElbow!.review).toBe(true);
    });

    it('reduces known COMFI systematic bias', () => {
      // Simulate what BlazePose returns for a true 90° elbow bend
      // BlazePose would read roughly 90/0.890 − 32.6/0.890 ≈ 64° (compressed)
      // After calibration: 0.890 * 64 + 32.6 ≈ 89.6° — close to true value
      const blazeReading = (90 - 32.6) / 0.890; // ~64.5°
      const raw: SegmentAngles = { leftElbow: est(blazeReading) };
      const cal = calibrateSegments(raw);
      expect(cal.leftElbow!.degrees).toBeCloseTo(90, 0);
    });
  });
});

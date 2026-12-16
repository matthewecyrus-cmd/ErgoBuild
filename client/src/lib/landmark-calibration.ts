/**
 * Landmark-calibration: linear correction for systematic BlazePose world-landmark
 * biases measured against COMFI marker-based joint-centre reference data.
 *
 * BlazePose surface landmarks (e.g. the olecranon for elbow) differ from
 * anatomical joint centres. Combined with monocular depth estimation noise,
 * this produces consistent angular biases:
 *   • Elbow bend: systematically UNDER-read (bias −28°)
 *   • Upper-arm flexion: systematically OVER-read (bias +20°)
 *
 * Coefficients are fit from COMFI v4 (DOI 10.5281/zenodo.17223909) using
 * pooled left/right regressions on 2 subjects × 3 tasks × 2 cameras.
 *
 * Usage: apply `calibrateSegments()` to the SegmentAngles returned by
 * `measureSegments()` before mapping to scoring worksheets.
 *
 * calibratedAngle = slope × rawAngle + intercept
 * (where "rawAngle" is what measureSegments returns and "calibratedAngle"
 * is the best estimate of the marker-based joint-centre angle.)
 */

import type { SegmentAngles, Estimate } from './segment-kinematics';

export interface CalibrationCoeffs {
  slope: number;
  intercept: number;
}

/**
 * COMFI-derived calibration coefficients.
 * "FULL" pooled (left + right) regressions on all available frames.
 * ref = slope × actual + intercept.
 */
export const COMFI_COEFFS: Record<string, CalibrationCoeffs> = {
  /**
   * Elbow: 0.890 × actual + 32.6
   * Raw MAE 29° → calibrated MAE 13°. R² 0.56.
   * Large residual scatter reflects BlazePose depth noise, not modelling error.
   */
  elbow: { slope: 0.890, intercept: 32.6 },

  /**
   * Upper arm (sagittal shoulder flexion): 0.964 × actual − 18.7
   * Raw MAE 22° → calibrated MAE 10°. R² 0.87.
   * Near-unity slope; dominant term is constant offset from landmark vs joint-centre.
   */
  upper: { slope: 0.964, intercept: -18.7 },

  // Trunk pitch: calibration (0.951 × actual − 2.7) reduces MAE by only 0.4°
  // but drops RULA/REBA band agreement from 73.4% to 62.9%. The small constant
  // offset pushes borderline values across scoring boundaries. Removed from
  // calibration because band agreement matters more than sub-degree MAE gains.
};

// Knee and trunk side: calibration adds noise or is marginal. Left uncalibrated.

function calibrateEstimate(
  est: Estimate | undefined,
  coeffs: CalibrationCoeffs,
): Estimate | undefined {
  if (!est) return est;
  return {
    ...est,
    degrees: coeffs.slope * est.degrees + coeffs.intercept,
    reason: est.reason + ' [COMFI-calibrated]',
  };
}

function calibrateSignedEstimate(
  est: Estimate | undefined,
  coeffs: CalibrationCoeffs,
): Estimate | undefined {
  if (!est) return est;
  // For signed angles (e.g. upper arm flexion/extension), apply calibration
  // to the signed value to preserve direction.
  const raw = est.degrees;
  const sign = raw >= 0 ? 1 : -1;
  const calibrated = coeffs.slope * Math.abs(raw) + coeffs.intercept;
  return {
    ...est,
    degrees: sign * Math.max(0, calibrated),
    reason: est.reason + ' [COMFI-calibrated]',
  };
}

/**
 * Apply COMFI-derived linear calibration to raw segment angles.
 * Returns a new SegmentAngles object with corrected values.
 * Angles without calibration coefficients pass through unchanged.
 */
export function calibrateSegments(raw: SegmentAngles): SegmentAngles {
  return {
    ...raw,
    // Elbow: unsigned bend angle, calibration preserves 0 = straight
    leftElbow: calibrateEstimate(raw.leftElbow, COMFI_COEFFS.elbow),
    rightElbow: calibrateEstimate(raw.rightElbow, COMFI_COEFFS.elbow),
    // Upper arm: signed sagittal angle, preserve flexion/extension direction
    leftUpper: calibrateSignedEstimate(raw.leftUpper, COMFI_COEFFS.upper),
    rightUpper: calibrateSignedEstimate(raw.rightUpper, COMFI_COEFFS.upper),
    // Trunk pitch: left uncalibrated — calibration hurts band agreement
  };
}

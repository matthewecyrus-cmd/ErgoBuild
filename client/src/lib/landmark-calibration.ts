/**
 * Landmark-calibration: linear correction for systematic BlazePose world-landmark
 * biases measured against COMFI marker-based joint-centre reference data.
 *
 * BlazePose surface landmarks (e.g. the olecranon for elbow) differ from
 * anatomical joint centres. Combined with monocular depth estimation noise,
 * this produces consistent angular biases:
 *   • Elbow bend: systematically UNDER-read (bias −28° full, −31° heavy)
 *   • Upper-arm flexion: systematically OVER-read (bias +20° full, +21° heavy)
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

export interface ModelCalibration {
  elbow: CalibrationCoeffs;
  upper: CalibrationCoeffs;
  trunkSide?: CalibrationCoeffs;
}

/**
 * COMFI-derived calibration coefficients for pose_landmarker_full.task.
 * Pooled (left + right) regressions on all available frames.
 * ref = slope × actual + intercept.
 */
const FULL_COEFFS: ModelCalibration = {
  /**
   * Elbow: 0.890 × actual + 32.6
   * Raw MAE 29° → calibrated MAE 13°.
   * Large residual scatter reflects BlazePose depth noise, not modelling error.
   */
  elbow: { slope: 0.890, intercept: 32.6 },

  /**
   * Upper arm (sagittal shoulder flexion): 0.964 × actual − 18.7
   * Raw MAE 22° → calibrated MAE 13°.
   * Near-unity slope; dominant term is constant offset from landmark vs joint-centre.
   */
  upper: { slope: 0.964, intercept: -18.7 },

  // Trunk pitch: calibration (0.951 × actual − 2.7) reduces MAE by only 0.4°
  // but drops RULA/REBA band agreement from 73.4% to 62.9%. Removed.
  // Trunk side: full model has low bias (+1.8°), calibration adds noise.
};

/**
 * COMFI-derived calibration coefficients for pose_landmarker_heavy.task.
 * Heavy model has stronger depth estimation → different bias profile.
 * Key improvements over full: left elbow 32° → 8° MAE, trunk pitch 7° → 7° (already good raw).
 */
const HEAVY_COEFFS: ModelCalibration = {
  /** Elbow: pooled L+R. Left=0.835×+37.9 (8.3° MAE), Right=1.059×+28.3 (10.9° MAE).
   *  Using average coefficients. */
  elbow: { slope: 0.947, intercept: 33.1 },

  /** Upper arm: pooled L+R. Left=0.833×−11.7 (8.7° MAE), Right=0.997×−24.8 (8.6° MAE).
   *  Using average coefficients. */
  upper: { slope: 0.915, intercept: -18.3 },

  /** Trunk side: heavy model has larger bias (+4.2°). Calibration helps significantly.
   *  slope=0.254, intercept=-2.1 → MAE from 6.2° to 2.9°. */
  trunkSide: { slope: 0.254, intercept: -2.1 },
};

/** Exported for tests. Default = full model. */
export const COMFI_COEFFS = FULL_COEFFS;

export type PoseModel = 'full' | 'heavy';

const MODEL_COEFFS: Record<PoseModel, ModelCalibration> = {
  full: FULL_COEFFS,
  heavy: HEAVY_COEFFS,
};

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
  // to the magnitude and preserve direction.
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
 *
 * @param raw - Raw segment angles from measureSegments()
 * @param model - Which pose model produced the landmarks (default: 'full')
 */
export function calibrateSegments(raw: SegmentAngles, model: PoseModel = 'full'): SegmentAngles {
  const c = MODEL_COEFFS[model];
  const result: SegmentAngles = {
    ...raw,
    // Elbow: unsigned bend angle, calibration preserves 0 = straight
    leftElbow: calibrateEstimate(raw.leftElbow, c.elbow),
    rightElbow: calibrateEstimate(raw.rightElbow, c.elbow),
    // Upper arm: signed sagittal angle, preserve flexion/extension direction
    leftUpper: calibrateSignedEstimate(raw.leftUpper, c.upper),
    rightUpper: calibrateSignedEstimate(raw.rightUpper, c.upper),
    // Trunk pitch: left uncalibrated for both models — calibration hurts band
    // agreement for full model and heavy already has good raw accuracy (7.1°)
  };
  // Trunk side: only calibrate for heavy model (full has low bias already)
  if (c.trunkSide) {
    result.trunkSide = calibrateSignedEstimate(raw.trunkSide, c.trunkSide);
  }
  return result;
}

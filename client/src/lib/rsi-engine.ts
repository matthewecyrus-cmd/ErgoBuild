/**
 * rsi-engine.ts — 2017 Revised Strain Index (RSI)
 *
 * Implements the methodology from:
 *   Garg, Moore & Kapellusch (2017). "The Revised Strain Index:
 *   an improved upper extremity exposure assessment model."
 *   Ergonomics, 60(7), 912-922.
 *
 * RSI = IM × EM × DM × PM × HM
 *
 * Each multiplier is computed by linear interpolation between published
 * anchor points from the RSI Assessment Worksheet.
 *
 * Risk classification:
 *   RSI ≤ 10 → job is probably safe
 *   RSI > 10 → job is probably hazardous
 */

// ═══════════════════════════════════════════════════════════════════════════
// PUBLISHED MULTIPLIER TABLES — Garg, Moore & Kapellusch (2017)
// ═══════════════════════════════════════════════════════════════════════════

/** IM (Intensity Multiplier) — by Borg CR-10 perceived exertion (0-10). */
const IM_TABLE: [number, number][] = [
  [0, 0.40], [1, 1.57], [2, 2.62], [3, 3.71], [4, 5.02],
  [5, 6.70], [6, 8.79], [7, 11.51], [8, 15.08], [9, 19.70], [10, 25.61],
];

/** EM (Efforts/Minute Multiplier) — by efforts per minute (0-100). */
const EM_TABLE: [number, number][] = [
  [0, 0.10], [10, 2.60], [20, 5.10], [30, 7.60], [40, 10.10],
  [50, 12.60], [60, 15.10], [70, 17.60], [80, 20.10], [90, 22.60], [100, 27.78],
];

/** DM (Duration per Exertion Multiplier) — by seconds per exertion (0-100). */
const DM_TABLE: [number, number][] = [
  [0, 0.45], [10, 3.55], [20, 6.65], [30, 9.75], [40, 12.85],
  [50, 15.95], [60, 19.05], [70, 22.00], [80, 24.56], [90, 26.82], [100, 28.84],
];

/**
 * PM (Posture Multiplier) — by wrist deviation angle in degrees (0-90).
 * Separate tables for flexion and extension per the published worksheet.
 */
const PM_FLEXION_TABLE: [number, number][] = [
  [0, 1.00], [10, 1.11], [20, 1.24], [30, 1.37], [40, 1.52],
  [50, 1.68], [60, 1.86], [70, 2.05], [80, 2.27], [90, 2.50],
];

const PM_EXTENSION_TABLE: [number, number][] = [
  [0, 1.00], [10, 1.00], [20, 1.00], [30, 1.00], [40, 1.03],
  [50, 1.11], [60, 1.25], [70, 1.45], [80, 1.70], [90, 2.01],
];

/** HM (Hours/Day Multiplier) — by hours worked per day (0-12). */
const HM_TABLE: [number, number][] = [
  [0, 0.20], [1, 0.52], [2, 0.62], [3, 0.70], [4, 0.77],
  [5, 0.83], [6, 0.89], [7, 0.95], [8, 1.00], [9, 1.05],
  [10, 1.10], [11, 1.15], [12, 1.20],
];

// ═══════════════════════════════════════════════════════════════════════════
// LINEAR INTERPOLATION
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Linear interpolation between published anchor points.
 * Clamps to table bounds (no extrapolation).
 */
export function interpolate(table: [number, number][], x: number): number {
  if (x <= table[0][0]) return table[0][1];
  if (x >= table[table.length - 1][0]) return table[table.length - 1][1];

  for (let i = 0; i < table.length - 1; i++) {
    const [x0, y0] = table[i];
    const [x1, y1] = table[i + 1];
    if (x >= x0 && x <= x1) {
      const t = (x - x0) / (x1 - x0);
      return y0 + t * (y1 - y0);
    }
  }
  return table[table.length - 1][1]; // fallback (should never reach)
}

// ═══════════════════════════════════════════════════════════════════════════
// RSI INPUT / OUTPUT TYPES
// ═══════════════════════════════════════════════════════════════════════════

/**
 * RSI worksheet inputs — Garg, Moore & Kapellusch (2017).
 * All values come from direct observation or task measurement.
 */
export interface RsiInputs {
  /** Intensity of exertion — Borg CR-10 scale (0-10).
   *  0=nothing, 1=very light, 3=moderate, 5=strong, 7=very strong, 10=maximal. */
  intensityBorg: number;

  /** Number of exertions per minute (0-100). */
  effortsPerMinute: number;

  /** Duration of each exertion in seconds (0-100). */
  durationPerExertion: number;

  /** Wrist deviation angle in degrees (0-90, always positive). */
  wristAngle: number;

  /** Whether the wrist deviation is flexion or extension. */
  wristDirection: 'flexion' | 'extension';

  /** Hours per day performing this task (0-12). */
  hoursPerDay: number;
}

export interface RsiResult {
  /** Raw RSI score (product of 5 multipliers). */
  rsi: number;

  /** Risk classification. */
  risk: 'safe' | 'hazardous';

  /** Individual multiplier values for transparency. */
  multipliers: {
    IM: number;
    EM: number;
    DM: number;
    PM: number;
    HM: number;
  };

  /** The inputs that produced this score. */
  inputs: RsiInputs;
}

// ═══════════════════════════════════════════════════════════════════════════
// RSI CALCULATION
// ═══════════════════════════════════════════════════════════════════════════

/**
 * Calculate Revised Strain Index.
 * RSI = IM × EM × DM × PM × HM
 * Risk: RSI > 10 = probably hazardous, RSI ≤ 10 = probably safe.
 *
 * Garg, Moore & Kapellusch (2017) exact methodology.
 */
export function calcRevisedSI(inputs: RsiInputs): RsiResult {
  const IM = interpolate(IM_TABLE, inputs.intensityBorg);
  const EM = interpolate(EM_TABLE, inputs.effortsPerMinute);
  const DM = interpolate(DM_TABLE, inputs.durationPerExertion);

  const pmTable = inputs.wristDirection === 'flexion' ? PM_FLEXION_TABLE : PM_EXTENSION_TABLE;
  const PM = interpolate(pmTable, inputs.wristAngle);

  const HM = interpolate(HM_TABLE, inputs.hoursPerDay);

  const rsi = IM * EM * DM * PM * HM;

  return {
    rsi: Math.round(rsi * 100) / 100, // 2 decimal places
    risk: rsi > 10 ? 'hazardous' : 'safe',
    multipliers: { IM, EM, DM, PM, HM },
    inputs,
  };
}

// Export tables for testing
export { IM_TABLE, EM_TABLE, DM_TABLE, PM_FLEXION_TABLE, PM_EXTENSION_TABLE, HM_TABLE };

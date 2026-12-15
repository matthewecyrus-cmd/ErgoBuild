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
 * Each multiplier is computed using the closed-form continuous equations
 * published in the paper (Equations 2–6). The appendix tables (A1–A5)
 * list sample values that agree with these equations.
 *
 * Risk classification:
 *   RSI ≤ 10 → job is probably safe
 *   RSI > 10 → job is probably hazardous
 */

// ═══════════════════════════════════════════════════════════════════════════
// PUBLISHED MULTIPLIER EQUATIONS — Garg, Moore & Kapellusch (2017)
// Equations 2–6, pp. 916–917
// ═══════════════════════════════════════════════════════════════════════════

/**
 * IM — Intensity Multiplier (Eq. 2)
 * Input: I = %MVC / 100 (fractional, 0 < I ≤ 1.0)
 *
 * For ErgoKit, the input comes as Borg CR-10 (0–10), so we convert:
 *   Borg CR-10 / 10 ≈ %MVC / 100 (Borg 1982 approximation)
 */
function calcIM(I: number): number {
  if (I <= 0) return 0.40;
  if (I <= 0.4) return 30.00 * I ** 3 - 15.60 * I ** 2 + 13.00 * I + 0.40;
  return 36.00 * I ** 3 - 33.30 * I ** 2 + 24.77 * I - 1.86;
}

/**
 * EM — Efforts/Minute Multiplier (Eq. 3)
 * Input: E = efforts per minute
 */
function calcEM(E: number): number {
  if (E <= 0) return 0.10;
  if (E <= 90) return 0.10 + 0.25 * E;
  return 0.00334 * E ** 1.96;
}

/**
 * DM — Duration per Exertion Multiplier (Eq. 4)
 * Input: D = seconds per exertion
 */
function calcDM(D: number): number {
  if (D <= 0) return 0.45;
  if (D <= 60) return 0.45 + 0.31 * D;
  return 19.17 * Math.log(D) - 59.44;
}

/**
 * PM — Posture Multiplier (Eq. 5)
 * Input: P = degrees of wrist posture (always positive)
 * Direction: 'flexion' or 'extension'
 */
function calcPM(P: number, direction: 'flexion' | 'extension'): number {
  if (direction === 'flexion') {
    return 1.2 * Math.exp(0.009 * P) - 0.2;
  }
  // Extension
  if (P <= 30) return 1.0;
  return 1.0 + 0.00028 * (P - 30) ** 2;
}

/**
 * HM — Hours/Day Multiplier (Eq. 6)
 * Input: H = hours per day
 */
function calcHM(H: number): number {
  if (H <= 0.05) return 0.20;
  return 0.042 * H + 0.090 * Math.log(H) + 0.477;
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

  /** Number of exertions per minute (0-100+). */
  effortsPerMinute: number;

  /** Duration of each exertion in seconds (0-100+). */
  durationPerExertion: number;

  /** Wrist deviation angle in degrees (0-90, always positive). */
  wristAngle: number;

  /** Whether the wrist deviation is flexion or extension. */
  wristDirection: 'flexion' | 'extension';

  /** Hours per day performing this task (0-24). */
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
 * Calculate Revised Strain Index using published continuous equations.
 * RSI = IM × EM × DM × PM × HM
 * Risk: RSI > 10 = probably hazardous, RSI ≤ 10 = probably safe.
 *
 * Garg, Moore & Kapellusch (2017) Equations 2–6.
 */
export function calcRevisedSI(inputs: RsiInputs): RsiResult {
  // Borg CR-10 / 10 → fractional intensity for Eq. 2
  const I = inputs.intensityBorg / 10;
  const IM = calcIM(I);
  const EM = calcEM(inputs.effortsPerMinute);
  const DM = calcDM(inputs.durationPerExertion);
  const PM = calcPM(inputs.wristAngle, inputs.wristDirection);
  const HM = calcHM(inputs.hoursPerDay);

  const rsi = IM * EM * DM * PM * HM;

  return {
    rsi: Math.round(rsi * 100) / 100,
    risk: rsi > 10 ? 'hazardous' : 'safe',
    multipliers: { IM, EM, DM, PM, HM },
    inputs,
  };
}

// Export individual multiplier functions for testing
export { calcIM, calcEM, calcDM, calcPM, calcHM };

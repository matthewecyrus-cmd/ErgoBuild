import {summarizeExposure,type ExposureSummary} from './exposure-summary';
/**
 * ErgoKit — Enterprise Ergonomics Engine
 * =========================================
 * Fully automated inference from MediaPipe BlazePose landmarks.
 *
 * Signal processing:
 *   1. EMA (Exponential Moving Average) jitter filter — smooths frame-to-frame noise
 *   2. Confidence / visibility gating — ignores joints below 65% confidence
 *   3. Torso-normalized 3D vector math — prevents false readings on body rotation
 *
 * Scoring algorithms:
 *   - RULA  (Rapid Upper Limb Assessment)
 *   - REBA  (Rapid Entire Body Assessment)
 *   - NIOSH Lifting Equation (Revised)
 *   - RSI   (Repetitive Strain Index)
 *
 * SCORING ENGINE: geometry remains Pose2Sim-inspired. Active RULA/REBA scoring
 * uses original-source worksheet-scoring through worksheet-adapter. Historical
 * parity is not validity; automated CV inputs remain provisional.
 */

import {
  calcAngles as p2sCalcAngles,
  type P2SAngles,
} from './pose2sim-engine';
import {candidateRula,candidateReba,type WorksheetContext} from './worksheet-adapter';
import {calculateLift,type LiftDraft} from './rnle';
import {revisedStrainIndex,type RevisedStrainInputs,type ObservedPosture} from './worksheet-scoring';
import {skeletalReviewReason,projectStableLimbs,fitObservedLimbs,type SkeletalQuality,type Edge,type CalibrationProfile} from './skeletal-calibration';
import {measureSegments,type SegmentAngles,type Estimate} from './segment-kinematics';
import {poseEvidence,validManual,type FrameEvidence,type JointEvidence,type ManualAngles} from './joint-evidence';

// ─── MediaPipe landmark indices (BlazePose 33-point model) ───────────────────
export const MP = {
  NOSE: 0,
  LEFT_EYE: 2, RIGHT_EYE: 5,
  LEFT_EAR: 7, RIGHT_EAR: 8,
  LEFT_SHOULDER: 11, RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13, RIGHT_ELBOW: 14,
  LEFT_WRIST: 15, RIGHT_WRIST: 16,
  LEFT_PINKY: 17, RIGHT_PINKY: 18,
  LEFT_INDEX: 19, RIGHT_INDEX: 20,
  LEFT_THUMB: 21, RIGHT_THUMB: 22,
  LEFT_HIP: 23, RIGHT_HIP: 24,
  LEFT_KNEE: 25, RIGHT_KNEE: 26,
  LEFT_ANKLE: 27, RIGHT_ANKLE: 28,
  LEFT_HEEL: 29, RIGHT_HEEL: 30,
  LEFT_FOOT_INDEX: 31, RIGHT_FOOT_INDEX: 32,
} as const;

// ─── Core types ──────────────────────────────────────────────────────────────
export interface Vec3 { x: number; y: number; z: number }

export interface Landmark extends Vec3 {
  visibility?: number; // 0–1 confidence from MediaPipe
}

export type Landmarks = Landmark[];

/** Convert MediaPipe camera-space world landmarks (Y down) into the
 * scoring engine's Y-up, pelvis-aligned coordinate system. This removes
 * camera yaw from trunk rotation without removing shoulder-pelvis twist. */
export function normalizeMediaPipeWorld(raw: Landmarks, rollDeg=0): Landmarks {
  // Positive roll = a true vertical line leans right at its top in the image.
  const a=(Number.isFinite(rollDeg)?Math.max(-45,Math.min(45,rollDeg)):0)*Math.PI/180;
  if(a!==0)raw=raw.map(p=>({...p,x:p.x*Math.cos(a)+p.y*Math.sin(a),y:p.y*Math.cos(a)-p.x*Math.sin(a)}));
  const l = raw[MP.LEFT_HIP], r = raw[MP.RIGHT_HIP];
  const dx = l && r ? r.x - l.x : 0, dz = l && r ? r.z - l.z : 0;
  const width = Math.hypot(dx, dz);
  const valid = Number.isFinite(width) && width > 1e-6;
  const cos = valid ? dx / width : 1, sin = valid ? dz / width : 0;
  return raw.map(p => ({ ...p, x: p.x * cos + p.z * sin, y: -p.y, z: -p.x * sin + p.z * cos }));
}

export type RiskLevel = 'negligible' | 'low' | 'medium' | 'high' | 'very-high';

export interface ScoreResult {
  score: number;
  riskLevel: RiskLevel;
  actionLevel: number;
  interpretation: string;
  components: Record<string, number>;
  confidence: number; // 0–1 average joint confidence used
  /** Conditional score range from unresolved wrist/neck/modifier inputs, not a confidence interval. */
  reviewRange?: [number,number];
  selectedSide?: 'left'|'right';
  notApplicable?: boolean; // true when method does not apply to this task type
}

export interface ErgoSnapshot {
  timestamp: number;
  rula: ScoreResult;
  reba: ScoreResult;
  niosh: ScoreResult;
  rsi: ScoreResult;
  angles: BodyAngles;
  overallRisk: RiskLevel;
  overallScore: number;
  /** Raw smoothed landmarks — stored for video replay overlay */
  landmarks?: Landmark[];
  sampleIndex?: number;
  jointEvidence?: JointEvidence;
  /** Unrounded segment geometry; independent of manual scoring overrides. */
  segmentAngles?: SegmentAngles;
  /** Retained in the saved record for method peak frames only, for local QA. */
  geometryLandmarks?: Landmark[];
  skeletalQuality?: {phase:SkeletalQuality['phase'];flagged:Edge[];severe:Edge[];references?:CalibrationProfile;edges?:SkeletalQuality['edges'];projection?:{applied:Edge[];maximumDisplacement:number};fit?:{applied:Edge[];maximumDisplacement:number;angles:SegmentAngles}};
}

export interface BodyAngles {
  neckFlexion: number;
  neckLateral: number;
  trunkFlexion: number;
  trunkLateral: number;
  trunkRotation: number;
  leftUpperArm: number;
  rightUpperArm: number;
  leftLowerArm: number;
  rightLowerArm: number;
  leftWrist: number;
  rightWrist: number;
  /** Knee flexion in degrees: 0 = straight, positive = bend. */
  leftKnee: number;
  rightKnee: number;
  hipFlexion: number;
  /** Shoulder abduction — arm raised out to the side (degrees). RULA/REBA +1 penalty ≥45°. */
  leftShoulderAbduction: number;
  rightShoulderAbduction: number;
  /** Forearm crossing midline — positive = arm crosses body center. RULA lower-arm +1 penalty. */
  leftForearmCross: number;
  rightForearmCross: number;
  /**
   * Raw output of the validated Pose2Sim engine for this frame. Carries the
   * boolean posture flags (shoulderRaised, armAbducted, laCross, wrBent,
   * bilateral) and signed joint angles that BodyAngles cannot represent.
   * calcRULA/calcREBA score from THIS object, not the mapped fields above, so
   * the scores match the validated engine exactly. Survives validateAngles()
   * (which spreads). Optional only so hand-built test fixtures stay valid.
   */
  _p2s?: P2SAngles;
}

export interface TaskProfile {
  taskName: string;
  /** kg — object weight for NIOSH */
  loadWeight: number;
  /** repetitions per minute */
  repRate: number;
  /** seconds per cycle */
  cycleDuration: number;
  /** horizontal distance from body to load (cm) for NIOSH */
  horizontalDistance: number;
  /** vertical origin height (cm) for NIOSH */
  verticalOrigin: number;
  /** vertical destination height (cm) for NIOSH */
  verticalDestination: number;
  /** asymmetry angle (degrees) for NIOSH */
  asymmetryAngle: number;
  /** coupling quality: 'good' | 'fair' | 'poor' */
  coupling: 'good' | 'fair' | 'poor';
  /** duration: 'short' (<1hr) | 'moderate' (1–2hr) | 'long' (>2hr) */
  duration: 'short' | 'moderate' | 'long';
  /** dominant side for RSI */
  dominantSide: 'left' | 'right' | 'bilateral';
  /** Explicit assessor confirmation, never inferred from knee bend. */
  seatedSupport?: boolean;
  /** Overrides apply to every sample ONLY for assessor-confirmed static clips. */
  staticManualAngles?: ManualAngles;
  worksheet?: WorksheetContext;
  /** Measured image roll; pitch must be level. */
  cameraRollDeg?: number;
  videoSampleRate?: 3|6|10;
  /** Independent RNLE measurements and applicability, never inferred from generic task defaults. */
  rnle?: LiftDraft;
  /** Independently measured task-level inputs, not estimated from body pose. */
  rsiInputs?: Partial<RevisedStrainInputs & {side:'left'|'right'}>;
}

export const DEFAULT_TASK_PROFILE: TaskProfile = {
  taskName: 'General Task',
  loadWeight: 0,        // No load assumed until user configures task
  repRate: 1,           // Low repetition rate — conservative default
  cycleDuration: 30,    // 30s cycle — non-repetitive default
  horizontalDistance: 25,
  verticalOrigin: 75,
  verticalDestination: 100,
  asymmetryAngle: 0,
  coupling: 'good',     // Good coupling assumed until user configures
  duration: 'short',    // Short duration — conservative default
  dominantSide: 'right',
};

// ─── CONFIDENCE THRESHOLD ────────────────────────────────────────────
export const VISIBILITY_THRESHOLD = 0.65;

// ─── MOTION PROFILE SYSTEM ───────────────────────────────────────────────────
/**
 * Motion profiles describe expected task posture, not anatomical validity.
 * All profiles use flexion from straight (0°). Display bands are descriptive
 * screening bands, not a declaration of safety. Do not clamp actual motion to
 * expected task ranges; unexpected postures can be the most important evidence.
 */
export type MotionProfileKey = 'standing-carry' | 'squat-lift' | 'dynamic' | 'sedentary';

export interface MotionProfile {
  key: MotionProfileKey;
  label: string;
  description: string;
  /** Physiological knee bounds (degrees of flexion from straight). */
  kneeMin: number;
  kneeMax: number;
  /** Expected knee display band, not a validated safety threshold. */
  kneeSafeMin: number;
  kneeSafeMax: number;
  /** Tracking quality thresholds: fraction of clamped frames */
  trackingGood: number;  // below this → Good
  trackingFair: number;  // below this → Fair (above → Poor)
}

export const MOTION_PROFILES: Record<MotionProfileKey, MotionProfile> = {
  'standing-carry': {
    key: 'standing-carry',
    label: 'Standing / Carry',
    description: 'Upright work, carrying or handling objects at waist-to-shoulder height.',
    kneeMin: 0,
    kneeMax: 150,
    kneeSafeMin: 0,
    kneeSafeMax: 30,
    trackingGood: 0.20,
    trackingFair: 0.40,
  },
  'squat-lift': {
    key: 'squat-lift',
    label: 'Squat / Lift',
    description: 'Repetitive squat-to-stand lifts; deep knee flexion is expected.',
    kneeMin: 0,
    kneeMax: 150,
    kneeSafeMin: 0,
    kneeSafeMax: 110,
    trackingGood: 0.25,
    trackingFair: 0.50,
  },
  'dynamic': {
    key: 'dynamic',
    label: 'Dynamic / Sport',
    description: 'High-speed whole-body tasks: throwing, overhead work, manual handling with rotation.',
    kneeMin: 0,
    kneeMax: 150,
    kneeSafeMin: 0,
    kneeSafeMax: 140,
    trackingGood: 0.40,
    trackingFair: 0.65,
  },
  'sedentary': {
    key: 'sedentary',
    label: 'Sedentary / Assembly',
    description: 'Seated or near-stationary work; knees near 90° throughout.',
    kneeMin: 0,
    kneeMax: 150,
    kneeSafeMin: 60,
    kneeSafeMax: 110,
    trackingGood: 0.15,
    trackingFair: 0.35,
  },
};

export const DEFAULT_MOTION_PROFILE: MotionProfileKey = 'standing-carry';

/**
 * Infer a sensible default motion profile from the task name string.
 * Used when the user has not explicitly chosen a profile.
 */
export function inferMotionProfile(taskName: string): MotionProfileKey {
  const lower = taskName.toLowerCase();
  if (/squat|lift|floor|crouch|kneel/.test(lower)) return 'squat-lift';
  if (/throw|bowl|sport|swing|overhead|dynamic|run|jump|carry.*throw|throw.*carry/.test(lower)) return 'dynamic';
  if (/sit|seat|desk|assembly|bench|station/.test(lower)) return 'sedentary';
  return 'standing-carry';
}

// ─── ANATOMICAL PLAUSIBILITY GUARD (ITEM 4) ───────────────────────────────────
/**
 * Per-joint absolute range limits (degrees).
 * Values outside these bounds are anatomically impossible for a healthy adult
 * and indicate a tracking artifact (landmark flip, occlusion, or model error).
 *
 * Sources:
 *   - Neck flexion/extension: Kapandji 2008 (0–80° flex, 0–50° ext)
 *   - Trunk flexion: White & Panjabi 1990 (0–90°)
 *   - Upper arm elevation: shoulder ROM 0–180° (abduction/flexion)
 *   - Lower arm (elbow): 0–150° flexion (0° = full extension)
 *   - Wrist deviation: 0–90° (combined flex/ext/radial/ulnar)
 *   - Knee: 0–150° flexion (0° = full extension)
 *   - Hip flexion: 0–120° (standing to seated)
 *
 * Any angle outside [0, maxPlausible] is clamped to the boundary AND flagged
 * as low-confidence so downstream scoring can apply a conservative fallback.
 */
export const ANATOMICAL_LIMITS: Record<Exclude<keyof BodyAngles, '_p2s'>, { min: number; max: number }> = {
  neckFlexion:           { min: 0,   max: 80  },
  neckLateral:           { min: 0,   max: 45  },
  trunkFlexion:          { min: 0,   max: 180 },
  trunkLateral:          { min: 0,   max: 90  },
  trunkRotation:         { min: 0,   max: 180 },
  leftUpperArm:          { min: 0,   max: 180 },
  rightUpperArm:         { min: 0,   max: 180 },
  leftLowerArm:          { min: 0,   max: 150 },
  rightLowerArm:         { min: 0,   max: 150 },
  leftWrist:             { min: 0,   max: 90  },
  rightWrist:            { min: 0,   max: 90  },
  leftKnee:              { min: 0,   max: 150 },
  rightKnee:             { min: 0,   max: 150 },
  hipFlexion:            { min: 0,   max: 180 }, // geometric trunk-thigh angle
  leftShoulderAbduction: { min: 0,   max: 180 },
  rightShoulderAbduction:{ min: 0,   max: 180 },
  leftForearmCross:      { min: 0,   max: 90  },
  rightForearmCross:     { min: 0,   max: 90  },
};

/**
 * Validate and clamp a BodyAngles object against anatomical limits.
 * Returns:
 *   - angles: clamped copy (values within plausible range)
 *   - implausibleJoints: list of joint names that were outside limits
 *   - lowConfidence: true if any joint was implausible (caller should flag the frame)
 *
 * Clamping strategy: we clamp to the boundary rather than discarding the frame
 * entirely, because a partially-visible frame still contains useful information
 * for other joints. The implausibleJoints list lets scoring functions apply
 * conservative fallbacks for only the affected joints.
 */
export function validateAngles(raw: BodyAngles, _profile?: MotionProfile): {
  angles: BodyAngles;
  implausibleJoints: string[];
  lowConfidence: boolean;
} {
  const angles = { ...raw };
  const implausibleJoints: string[] = [];

  for (const key of Object.keys(ANATOMICAL_LIMITS) as (keyof typeof ANATOMICAL_LIMITS)[]) {
    const { min, max } = ANATOMICAL_LIMITS[key];
    const v = angles[key];
    if (typeof v !== "number" || !Number.isFinite(v) || v < min || v > max) {
      implausibleJoints.push(key);
      // Clamp to nearest boundary
      angles[key] = typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : min;
    }
  }

  return {
    angles,
    implausibleJoints,
    lowConfidence: implausibleJoints.length > 0,
  };
}

/**
 * Confidence threshold below which a frame is considered low-confidence
 * for scoring purposes. Frames with avgConfidence < this value are still
 * processed but their scores are down-weighted in the outlier filter.
 * (Separate from VISIBILITY_THRESHOLD which gates individual joints.)
 */
export const LOW_CONFIDENCE_FRAME_THRESHOLD = 0.55;

// ─── EMA FILTER ──────────────────────────────────────────────────────────────
/**
 * Exponential Moving Average filter state.
 * alpha: smoothing factor 0–1. Lower = smoother but more lag.
 * Recommended: 0.25 for ergonomics (good balance of responsiveness vs. stability)
 */
export class EMAFilter {
  private state: Record<number, Landmark> = {};
  // MAX_JUMP: maximum allowed normalized displacement per frame (0.0–1.0 of frame width)
  // Landmarks that jump more than this are clamped to prevent "shooting off" artifacts
  // during fast motion where MediaPipe returns spurious high-confidence predictions
  private readonly MAX_JUMP = 0.18;

  constructor(private alpha: number = 0.25) {}

  /** Apply EMA with velocity clamping to a full landmarks array. Returns smoothed copy. */
  smooth(raw: Landmarks): Landmarks {
    return raw.map((lm, i) => {
      const prev = this.state[i];
      if (!prev) {
        this.state[i] = { ...lm };
        return { ...lm };
      }

      // Velocity clamp: limit how far a landmark can move in one frame
      // This suppresses tracking jump artifacts during fast motion
      const dx = lm.x - prev.x;
      const dy = lm.y - prev.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      let cx = lm.x, cy = lm.y;
      if (dist > this.MAX_JUMP) {
        const scale = this.MAX_JUMP / dist;
        cx = prev.x + dx * scale;
        cy = prev.y + dy * scale;
      }

      const smoothed: Landmark = {
        x: this.alpha * cx + (1 - this.alpha) * prev.x,
        y: this.alpha * cy + (1 - this.alpha) * prev.y,
        z: this.alpha * lm.z + (1 - this.alpha) * prev.z,
        visibility: lm.visibility,
      };
      this.state[i] = smoothed;
      return smoothed;
    });
  }

  reset() { this.state = {}; }
}

// ─── VECTOR MATH ─────────────────────────────────────────────────────────────
function sub(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}
function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
function mag(v: Vec3): number {
  return Math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}
function norm(v: Vec3): Vec3 {
  const m = mag(v) || 1e-9;
  return { x: v.x / m, y: v.y / m, z: v.z / m };
}
function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

/**
 * Angle (degrees) between vectors BA and BC at vertex B.
 */
function angleBetween(a: Vec3, b: Vec3, c: Vec3): number {
  const ba = norm(sub(a, b));
  const bc = norm(sub(c, b));
  const cosTheta = Math.max(-1, Math.min(1, dot(ba, bc)));
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

/**
 * Project vector v onto the plane defined by normal n.
 */
function projectOntoPlane(v: Vec3, n: Vec3): Vec3 {
  const nn = norm(n);
  const d = dot(v, nn);
  return { x: v.x - d * nn.x, y: v.y - d * nn.y, z: v.z - d * nn.z };
}

/**
 * Torso coordinate frame from shoulder and hip midpoints.
 * Returns { forward, up, right } unit vectors.
 */
function torsoFrame(lm: Landmarks): { forward: Vec3; up: Vec3; right: Vec3 } | null {
  const ls = lm[MP.LEFT_SHOULDER], rs = lm[MP.RIGHT_SHOULDER];
  const lh = lm[MP.LEFT_HIP], rh = lm[MP.RIGHT_HIP];
  if (
    (ls.visibility ?? 0) < VISIBILITY_THRESHOLD ||
    (rs.visibility ?? 0) < VISIBILITY_THRESHOLD ||
    (lh.visibility ?? 0) < VISIBILITY_THRESHOLD ||
    (rh.visibility ?? 0) < VISIBILITY_THRESHOLD
  ) return null;

  const midShoulder: Vec3 = { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2, z: (ls.z + rs.z) / 2 };
  const midHip: Vec3 = { x: (lh.x + rh.x) / 2, y: (lh.y + rh.y) / 2, z: (lh.z + rh.z) / 2 };

  const up = norm(sub(midShoulder, midHip));
  const right = norm(sub(rs, ls));
  const forward = norm(cross(right, up));

  return { forward, up, right };
}

/**
 * Confidence-gated angle: returns null if any joint is below threshold.
 */
function gatedAngle(
  lm: Landmarks,
  a: number, b: number, c: number
): { angle: number; confidence: number } | null {
  const la = lm[a], lb = lm[b], lc = lm[c];
  const minVis = Math.min(la.visibility ?? 0, lb.visibility ?? 0, lc.visibility ?? 0);
  if (minVis < VISIBILITY_THRESHOLD) return null;
  return {
    angle: angleBetween(la, lb, lc),
    confidence: minVis,
  };
}

// ─── HOLD-LAST-VALID ANGLE STATE ─────────────────────────────────────────────
// When a joint drops below the visibility threshold we return the previous
// valid value instead of 0°. This eliminates the "all-green flash" on occlusion.
let _lastValidAngles: BodyAngles | null = null;
/** Reset hold-last-valid state (call when starting a new session). */
export function resetAngleState() { _lastValidAngles = null; }

// ─── BODY ANGLE EXTRACTION ───────────────────────────────────────────────────
export function extractAngles(lm: Landmarks, isWorld: boolean = false): { angles: BodyAngles; avgConfidence: number } {
  // Average detection confidence over the key load-bearing joints (unchanged
  // metric — still used by computeSnapshot's visibility gate).
  const keyJoints = [
    MP.LEFT_SHOULDER, MP.RIGHT_SHOULDER, MP.LEFT_ELBOW, MP.RIGHT_ELBOW,
    MP.LEFT_WRIST, MP.RIGHT_WRIST, MP.LEFT_HIP, MP.RIGHT_HIP,
    MP.LEFT_KNEE, MP.RIGHT_KNEE,
  ];
  const avgConfidence = keyJoints.reduce((s, i) => s + (lm[i]?.visibility ?? 0), 0) / keyJoints.length;

  // Run the validated Pose2Sim engine. Pass worldLandmarks with isWorld=true
  // (the validated path); image landmarks with isWorld=false are a fallback.
  const p = p2sCalcAngles(
    lm as unknown as { x: number; y: number; z: number; visibility?: number }[],
    isWorld,
  );

  // Map the engine's angle object into ErgoKit's BodyAngles for the heat-map,
  // body-region rollup, and the plausibility-guard tracking metric. SCORING
  // does NOT use these mapped fields — calcRULA/calcREBA read angles._p2s — so
  // approximations here (boolean flags expanded to representative angles, hip
  // proxied by trunk) never affect RULA/REBA validity.
  // Refine metric world-landmark geometry. The standalone legacy calculator
  // remains available for parity tests; these estimates require field QA.
  const mid = (a: Vec3, b: Vec3): Vec3 => ({x:(a.x+b.x)/2,y:(a.y+b.y)/2,z:(a.z+b.z)/2});
  const shoulders=mid(lm[MP.LEFT_SHOULDER],lm[MP.RIGHT_SHOULDER]);
  const hips=mid(lm[MP.LEFT_HIP],lm[MP.RIGHT_HIP]);
  const torso=sub(shoulders,hips);
  const ear=mid(lm[MP.LEFT_EAR],lm[MP.RIGHT_EAR]);
  const head=sub(ear,shoulders);
  if (isWorld) {
    p.neckVertical=p.nf;
    const forwardZ=lm[MP.NOSE].z-ear.z;
    if (Math.abs(forwardZ)>0.02 && mag(torso)>0.05 && mag(head)>0.03) {
      const f=Math.sign(forwardZ);
      const delta=Math.atan2(f*head.z,head.y)-Math.atan2(f*torso.z,torso.y);
      p.neckRelativeSigned=Math.atan2(Math.sin(delta),Math.cos(delta))*180/Math.PI;
      p.nf=Math.abs(p.neckRelativeSigned);
    }
    // Two finger landmarks approximate a hand axis better than one curled
    // index landmark. It is still a coarse bend, not radial/ulnar deviation.
    const wristAxis=(elbow:number,wrist:number,index:number,pinky:number,old:number)=>{
      const w=lm[wrist], i=lm[index], k=lm[pinky];
      const a=mag(sub(i,w)), b=mag(sub(k,w));
      if(Math.min(i.visibility??0,k.visibility??0,w.visibility??0)<0.5 ||
         Math.min(a,b)<0.025 || Math.max(a,b)>0.25 || Math.max(a,b)/Math.min(a,b)>2.5) return old;
      const center=mid(i,k);
      return mag(sub(center,w))<0.025 ? old : -(180-angleBetween(lm[elbow],w,center));
    };
    p.joints.lWrist=wristAxis(MP.LEFT_ELBOW,MP.LEFT_WRIST,MP.LEFT_INDEX,MP.LEFT_PINKY,p.joints.lWrist);
    p.joints.rWrist=wristAxis(MP.RIGHT_ELBOW,MP.RIGHT_WRIST,MP.RIGHT_INDEX,MP.RIGHT_PINKY,p.joints.rWrist);
    p.wr=Math.max(Math.abs(p.joints.lWrist),Math.abs(p.joints.rWrist));
    // Overall bend does not establish the extra deviation modifier.
    // Explicitly require manual review of deviation and twist.
    p.wrBent=false;
  }
  const hipBend=(h:number,k:number)=>{
    const hip=lm[h];
    return 180-angleBetween({x:hip.x+torso.x,y:hip.y+torso.y,z:hip.z+torso.z},hip,lm[k]);
  };
  const angles: BodyAngles = {
    neckFlexion: p.nf,
    neckLateral: p.ns,
    trunkFlexion: p.tf,
    trunkLateral: p.ts,
    trunkRotation: p.trunkRot,
    leftUpperArm: Math.abs(p.joints.lShoulder),
    rightUpperArm: Math.abs(p.joints.rShoulder),
    leftLowerArm: Math.abs(p.joints.lElbow),
    rightLowerArm: Math.abs(p.joints.rElbow),
    leftWrist: Math.abs(p.joints.lWrist),
    rightWrist: Math.abs(p.joints.rWrist),
    // Knee as FLEXION from straight (0 = straight leg), matching both the
    // anatomical limit (max 150) and the report display ("Knee Bend", safe 0-30).
    // Previously stored 180 - flexion (an included angle), so a straight standing
    // leg mapped to ~170 — over the 150 limit — and was clamped every frame,
    // inflating the "clamped frames / Poor tracking" metric and displaying as a
    // catastrophic bend. Store flexion directly.
    leftKnee: Math.abs(p.joints.lKnee),
    rightKnee: Math.abs(p.joints.rKnee),
    hipFlexion: Math.max(hipBend(MP.LEFT_HIP,MP.LEFT_KNEE),hipBend(MP.RIGHT_HIP,MP.RIGHT_KNEE)),
    leftShoulderAbduction: p.armAbducted ? 45 : 0,
    rightShoulderAbduction: p.armAbducted ? 45 : 0,
    leftForearmCross: p.laCross ? 16 : 0,
    rightForearmCross: p.laCross ? 16 : 0,
    _p2s: p,
  };

  _lastValidAngles = angles;
  return { angles, avgConfidence };
}

/** Same-side scoring, leaving the historical direct calculator callable. */
function sideAngles(p:P2SAngles,side:'left'|'right'):P2SAngles{
  const left=side==='left';
  return {...p,upperSigned:left?p.leftUpperSigned:p.rightUpperSigned,ua:Math.abs(left?p.joints.lShoulder:p.joints.rShoulder),la:Math.abs(left?p.joints.lElbow:p.joints.rElbow),wr:Math.abs(left?p.joints.lWrist:p.joints.rWrist),armAbducted:!!(left?p.leftAbducted:p.rightAbducted),laCross:!!(left?p.leftCross:p.rightCross)};
}
/** Sensitivity to selected unresolved inputs, not statistical or complete bounds.
 * Assessor-confirmed static posture overrides are not varied.
 */
export function conditionalScoreRange(p:P2SAngles,task:TaskProfile,q:JointEvidence):{rula:[number,number];reba:[number,number]}{
  const ranges={rula:[0,0] as [number,number],reba:[0,0] as [number,number]};
  for(const side of ['left','right'] as const){
    const a=sideAngles(p,side), m=task.worksheet?.staticPosture?.[side];
    const wrist=q[side==='left'?'leftWrist':'rightWrist'];
    const wrists=m?.wrist!==undefined?[m.wrist]:wrist?.source==='manual'?[a.wr]:[0,10,30,a.wr];
    const necks=m?.neck!==undefined?[m.neck]:q.neckFlexion?.source==='manual'?[a.neckRelativeSigned??a.nf]:[-25,0,15,30,a.neckRelativeSigned??a.nf];
    const upper=m?.upper!==undefined?[m.upper]:q[side==='left'?'leftUpperArm':'rightUpperArm']?.review?[-30,0,30,70,110,a.upperSigned??a.ua]:[a.upperSigned??a.ua];
    const lower=m?.elbow!==undefined?[m.elbow]:q[side==='left'?'leftLowerArm':'rightLowerArm']?.review?[30,80,a.la]:[a.la];
    const options=(v:boolean|undefined)=>v===undefined?[false,true]:[v];
    let rmin=7,rmax=1,bmin=15,bmax=1;
    for(const wrist of wrists)for(const neck of necks)for(const upperAngle of upper)for(const elbow of lower)
    for(const wristDeviated of options(m?.wristDeviated))for(const wristEndRange of options(m?.wristEndRange))
    for(const shoulderRaised of options(m?.shoulderRaised))for(const armSupported of options(m?.armSupported)){
      const x:Partial<ObservedPosture>={wrist,neck,upper:upperAngle,elbow,wristDeviated,wristEndRange,wristTwisted:m?.wristTwisted??wristEndRange,shoulderRaised,armSupported};
      const r=candidateRula(a,task,side,x).fs,b=candidateReba(a,task,side,x).fs;
      rmin=Math.min(rmin,r);rmax=Math.max(rmax,r);bmin=Math.min(bmin,b);bmax=Math.max(bmax,b);
    }
    const r=candidateRula(a,task,side).fs,b=candidateReba(a,task,side).fs;
    ranges.rula=[Math.max(ranges.rula[0],Math.min(rmin,r)),Math.max(ranges.rula[1],Math.max(rmax,r))];
    ranges.reba=[Math.max(ranges.reba[0],Math.min(bmin,b)),Math.max(ranges.reba[1],Math.max(bmax,b))];
  }
  return ranges;
}

// ─── RULA CALCULATOR ─────────────────────────────────────────────────────────
export function calcRULA(angles: BodyAngles, task: TaskProfile, confidence: number): ScoreResult {
  const p = angles._p2s;
  if (!p) {
    return {
      score: 0, riskLevel: 'negligible', actionLevel: 0,
      interpretation: 'No pose data for this frame.',
      components: {}, confidence, notApplicable: true,
    };
  }
  const candidates=p.independentSides?(['left','right'] as const).map(side=>({side,result:candidateRula(sideAngles(p,side),task,side)})): [{side:undefined,result:candidateRula(p,task)}];
  const chosen=candidates.reduce((a,b)=>b.result.fs>a.result.fs?b:a);
  const r=chosen.result;
  const grandScore = r.fs;

  let actionLevel = 1;
  if (grandScore >= 7) actionLevel = 4;
  else if (grandScore >= 5) actionLevel = 3;
  else if (grandScore >= 3) actionLevel = 2;

  const interpretations: Record<number, string> = {
    1: 'Acceptable posture. Investigate if sustained.',
    2: 'Acceptable posture. Investigate if sustained.',
    3: 'Further investigation required. Changes may be needed.',
    4: 'Further investigation required. Changes may be needed.',
    5: 'Investigate and implement changes soon.',
    6: 'Investigate and implement changes soon.',
    7: 'Implement changes immediately.',
  };

  const riskLevel: RiskLevel = grandScore >= 7 ? 'very-high' : grandScore >= 5 ? 'high' : grandScore >= 3 ? 'medium' : 'low';

  return {
    score: grandScore,
    riskLevel,
    actionLevel,
    interpretation: interpretations[grandScore] ?? 'Evaluate posture.',
    components: {
      upperArm: r.ua, lowerArm: r.la, wrist: r.wr, neck: r.nk, trunk: r.tr, legs: r.lg,
      armWristScore: r.wristArmScore, neckTrunkScore: r.neckTrunkLegScore, poseScoreA:r.poseScoreA,poseScoreB:r.poseScoreB, wristTwist:r.tw,muscleA:r.muscleA,muscleB:r.muscleB,forceA:r.forceA,forceB:r.forceB,
      ...(p.independentSides?{leftScore:candidates[0].result.fs,rightScore:candidates[1].result.fs}:{}),
    },
    confidence, selectedSide:chosen.side,
  };
}

// ─── REBA CALCULATOR ─────────────────────────────────────────────────────────
export function calcREBA(angles: BodyAngles, task: TaskProfile, confidence: number): ScoreResult {
  const p = angles._p2s;
  if (!p) {
    return {
      score: 0, riskLevel: 'negligible', actionLevel: 0,
      interpretation: 'No pose data for this frame.',
      components: {}, confidence, notApplicable: true,
    };
  }
  const candidates=p.independentSides?(['left','right'] as const).map(side=>({side,result:candidateReba(sideAngles(p,side),task,side)})): [{side:undefined,result:candidateReba(p,task)}];
  const chosen=candidates.reduce((a,b)=>b.result.fs>a.result.fs?b:a);
  const r=chosen.result;
  const rebaScore = r.fs;

  let actionLevel = 0;
  if (rebaScore >= 11) actionLevel = 4;
  else if (rebaScore >= 8) actionLevel = 3;
  else if (rebaScore >= 4) actionLevel = 2;
  else if (rebaScore >= 2) actionLevel = 1;

  const interpretations: Record<number, string> = {
    1: 'Negligible risk. No action required.',
    2: 'Low risk. Change may be needed.',
    3: 'Low risk. Change may be needed.',
    4: 'Medium risk. Further investigation, change soon.',
    5: 'Medium risk. Further investigation, change soon.',
    6: 'Medium risk. Further investigation, change soon.',
    7: 'Medium risk. Further investigation, change soon.',
    8: 'High risk. Investigate and implement changes.',
    9: 'High risk. Investigate and implement changes.',
    10: 'High risk. Investigate and implement changes.',
    11: 'Very high risk. Implement changes immediately.',
  };

  const riskLevel: RiskLevel = rebaScore >= 11 ? 'very-high' : rebaScore >= 8 ? 'high' : rebaScore >= 4 ? 'medium' : rebaScore >= 2 ? 'low' : 'negligible';

  return {
    score: rebaScore,
    riskLevel,
    actionLevel,
    interpretation: interpretations[Math.min(rebaScore, 11)] ?? 'Very high risk. Implement changes immediately.',
    components: {
      neck: r.nk, trunk: r.tr, legs: r.lg, upperArm: r.ua, lowerArm: r.la, wrist: r.wr,
      postureScoreA: r.postureScoreA, postureScoreB: r.postureScoreB, scoreA:r.scoreA,scoreB:r.scoreB, load:r.force,coupling:r.coupling,activity:r.activity,
      ...(p.independentSides?{leftScore:candidates[0].result.fs,rightScore:candidates[1].result.fs}:{}),
    },
    confidence, selectedSide:chosen.side,
  };
}

// ─── NIOSH LIFTING EQUATION (2021 revision) ───────────────────────
/** The task's generic weight/repetition fields are not measured RNLE inputs. */
export function calcNIOSH(task:TaskProfile,confidence:number):ScoreResult{
  const result=calculateLift(task.seatedSupport===true&&task.rnle?{...task.rnle,applicability:'excluded'}:task.rnle);
  if(!('origin' in result)){
    return {score:0,riskLevel:'negligible',actionLevel:0,notApplicable:true,interpretation:'N/A — '+result.reason,components:{},confidence:0};
  }
  const selected=result.limiting==='destination'?result.destination!:result.origin;
  const components:Record<string,number>={...selected,LI:selected.LI??0,LC:23,
    RWL:result.RWL,originRWL:result.origin.RWL,originFM:result.origin.FM,originCM:result.origin.CM,originHM:result.origin.HM,originVM:result.origin.VM,originAM:result.origin.AM,
    durationCode:result.duration==='short'?1:result.duration==='moderate'?2:3,
    totalWorkMinutes:result.totalWork,maxBlockMinutes:result.maxBlock,
    frequency:result.frequency,limitingDestination:result.limiting==='destination'?1:0,
    ...((result.origin.LI!==null)?{originLI:result.origin.LI}:{}),
    ...(result.destination?{destinationRWL:result.destination.RWL,destinationHM:result.destination.HM,destinationVM:result.destination.VM,destinationAM:result.destination.AM,destinationCM:result.destination.CM,destinationFM:result.destination.FM,...(result.destination.LI!==null?{destinationLI:result.destination.LI}:{})}:{})
  };
  if(result.status==='outside-limits')return {score:0,riskLevel:'very-high',actionLevel:3,notApplicable:true,interpretation:'No finite LI — '+result.reason,components,confidence};
  const LI=result.LI;
  const riskLevel:RiskLevel=LI>=3?'very-high':LI>=2?'high':LI>1?'medium':'low';
  return {score:LI,riskLevel,actionLevel:LI>=3?3:LI>=2?2:LI>1?1:0,
    interpretation:LI>1?'NIOSH LI exceeds 1.0; investigate and reduce lifting demands.':'NIOSH LI at or below 1.0; does not establish absence of risk.',
    components,confidence};
}

// ─── RSI (Revised Strain Index, 2017) ────────────────────────────────────
/** RSI uses observed task exposure per hand. No CV/load-weight substitutions. */
export function calcRSI(_angles: BodyAngles, task: TaskProfile, confidence: number): ScoreResult {
  const na=(message:string):ScoreResult=>({score:0,riskLevel:'negligible',actionLevel:0,interpretation:'N/A — '+message,components:{},confidence:0,notApplicable:true});
  const input=task.rsiInputs as (RevisedStrainInputs & {side:'left'|'right'})|undefined;
  if(!input||!['left','right'].includes(input.side))return na('Enter independently assessed intensity, effort frequency, effort duration, signed wrist posture, daily exposure and hand.');
  try {
    const {score,IM,EM,DM,PM,HM,aboveThreshold}=revisedStrainIndex(input);
    return {score,riskLevel:aboveThreshold?'high':'low',actionLevel:aboveThreshold?2:0,
      interpretation:aboveThreshold?'2017 RSI above the proposed 10-point threshold; investigate exposure.':'2017 RSI at or below the proposed 10-point threshold; does not establish safety.',
      components:{IM,EM,DM,PM,HM,intensity:input.intensity,effortsPerMinute:input.effortsPerMinute,secondsPerEffort:input.secondsPerEffort,wristFlexion:input.wristFlexion,hoursPerDay:input.hoursPerDay},confidence,selectedSide:input.side};
  } catch {return na('Invalid or inconsistent independently measured RSI inputs. Check units and effort duty cycle.');}
}

// ─── OVERALL RISK AGGREGATOR ─────────────────────────────────────────────────
const RISK_ORDER: RiskLevel[] = ['negligible', 'low', 'medium', 'high', 'very-high'];

export function aggregateRisk(scores: ScoreResult[]): { overallRisk: RiskLevel; overallScore: number } {
  const maxRisk = scores.reduce<RiskLevel>((max, s) => {
    return RISK_ORDER.indexOf(s.riskLevel) > RISK_ORDER.indexOf(max) ? s.riskLevel : max;
  }, 'negligible');

  // Compatibility display indicator only; do not combine incomparable raw method scales.
  const overallScore = RISK_ORDER.indexOf(maxRisk)*2.5;

  return { overallRisk: maxRisk, overallScore };
}

/// ─── FULL SNAPSHOT CALCULATOR ────────────────────────────────────────────
export function computeSnapshot(
  smoothedLandmarks: Landmarks,
  task: TaskProfile,
  motionProfile?: MotionProfile,
  isWorld: boolean = false,
  evidence?: FrameEvidence,
): ErgoSnapshot | null {
  if (smoothedLandmarks.length < 33 || smoothedLandmarks.some(l => !l || ![l.x, l.y, l.z].every(Number.isFinite))) return null;
  const { angles: rawAngles, avgConfidence } = extractAngles(smoothedLandmarks, isWorld);
  const quality=evidence ? poseEvidence(evidence.image ?? smoothedLandmarks,isWorld) : undefined;
  const rawSegments=evidence&&isWorld?measureSegments(smoothedLandmarks):undefined;
  // COMFI regressions are experimental; do not score with in-sample fitted angles.
  const segments=rawSegments;
  if(evidence && quality && rawAngles._p2s){
    const p=rawAngles._p2s;
    const mark=(key:string,estimate:Estimate|undefined)=>{
      const previous=quality[key];
      const v=estimate?Math.min(estimate.visibility,previous?.visibility??1):previous?.visibility;
      quality[key]=estimate?{source:'pose',visibility:v,review:estimate.review||!!previous?.review||(v??0)<.65,reason:estimate.reason}:{source:'unavailable',visibility:v,review:true,reason:'Segment geometry unavailable; legacy magnitude is an unverified fallback'};
    };
    const set=(key:keyof BodyAngles,estimate:Estimate|undefined,apply:(d:number)=>void)=>{
      mark(key,estimate);if(estimate)apply(estimate.degrees);
    };
    set('trunkFlexion',segments?.trunkPitch,d=>{p.trunkPitchSigned=d;p.tf=rawAngles.trunkFlexion=Math.abs(d);});
    set('trunkLateral',segments?.trunkSide,d=>{p.ts=rawAngles.trunkLateral=Math.abs(d);});
    set('trunkRotation',segments?.trunkTwist,d=>{p.trunkRot=rawAngles.trunkRotation=Math.abs(d);});
    set('neckFlexion',segments?.headPitch,d=>{p.headPitchRelative=d;p.neckRelativeSigned=d;p.nf=rawAngles.neckFlexion=Math.abs(d);});
    if(segments?.headPitchVertical)p.headPitchVertical=segments.headPitchVertical.degrees;
    if(!segments?.headPitch)delete p.neckRelativeSigned; // no unverified direction from nose depth
    set('neckLateral',segments?.headSide,d=>{p.ns=rawAngles.neckLateral=Math.abs(d);});
    mark('headTwist',segments?.headTwist);
    if(segments?.headTwist)p.headTwistSigned=segments.headTwist.degrees;
    const mapSide=(side:'left'|'right')=>{
      const left=side==='left',upper=left?'leftUpperArm':'rightUpperArm',elbow=left?'leftLowerArm':'rightLowerArm',knee=left?'leftKnee':'rightKnee',ab=left?'leftShoulderAbduction':'rightShoulderAbduction';
      set(upper,segments?.[left?'leftUpper':'rightUpper'],d=>{rawAngles[upper]=Math.abs(d);if(left){p.leftUpperSigned=d;p.joints.lShoulder=d;}else{p.rightUpperSigned=d;p.joints.rShoulder=d;}});
      // Pure coronal reach has no well-defined sagittal projection; keep a
      // reviewable elevation fallback rather than silently calling it neutral.
      if(!segments?.[left?'leftUpper':'rightUpper']&&segments?.[left?'leftElevation':'rightElevation']){
        const d=segments[left?'leftElevation':'rightElevation']!.degrees;
        rawAngles[upper]=d;if(left)p.joints.lShoulder=d;else p.joints.rShoulder=d;
      }
      set(elbow,segments?.[left?'leftElbow':'rightElbow'],d=>{rawAngles[elbow]=d;if(left)p.joints.lElbow=d;else p.joints.rElbow=d;});
      set(knee,segments?.[left?'leftKnee':'rightKnee'],d=>{rawAngles[knee]=d;if(left)p.joints.lKnee=d;else p.joints.rKnee=d;});
      set(ab,segments?.[left?'leftAbduction':'rightAbduction'],d=>{rawAngles[ab]=Math.abs(d);if(left)p.leftAbducted=d>20;else p.rightAbducted=d>20;});
      const crossed=segments?.[left?'leftCross':'rightCross'];
      if(left){p.leftCross=crossed??false;rawAngles.leftForearmCross=crossed?16:0;}else{p.rightCross=crossed??false;rawAngles.rightForearmCross=crossed?16:0;}
    };
    mapSide('left');mapSide('right');
    p.kneeFlex=Math.max(rawAngles.leftKnee,rawAngles.rightKnee);
    // Ankle heights alone cannot determine load distribution or support.
    quality.legSupport={source:'unavailable',review:true,reason:'Weight distribution and support require assessor confirmation'};
    quality.hipFlexion={source:'pose',review:true,reason:'Trunk-thigh geometry is not isolated hip-joint flexion'};
    // Preserve the old unsigned display only as a candidate; support and axial rotation are not verified.
    quality.leftForearmCross={source:segments?.leftCross===undefined?'unavailable':'pose',review:true,reason:'Forearm crossing/outside-body estimate; confirm worksheet modifier'};
    quality.rightForearmCross={source:segments?.rightCross===undefined?'unavailable':'pose',review:true,reason:'Forearm crossing/outside-body estimate; confirm worksheet modifier'};
    for(const side of ['left','right'] as const){
      const key=side==='left'?'leftWrist':'rightWrist';
      const hand=evidence.hands?.[side];
      quality[key]=hand?{source:'hand',review:true,reason:'Dedicated palm-axis bend; plane and twist unverified'}:{source:'unavailable',review:true,reason:'No unambiguous dedicated hand match; pose-only candidate'};
      if(hand&&validManual(key,hand.bend)){
        rawAngles[key]=hand.bend;
        if(side==='left')p.joints.lWrist=-hand.bend;else p.joints.rWrist=-hand.bend;
      }
    }
    for(const [key,value] of Object.entries(evidence.manual??{})){
      if(!validManual(key,value))continue;
      if(key==='neckRelativeSigned'){p.neckRelativeSigned=value;p.nf=Math.abs(value);rawAngles.neckFlexion=p.nf;quality.neckFlexion={source:'manual',review:false,reason:'Assessor-confirmed static cervical angle'};}
      else if(key==='leftWrist'||key==='rightWrist'||key==='leftLowerArm'||key==='rightLowerArm'||key==='leftUpperArm'||key==='rightUpperArm'){
        rawAngles[key]=Math.abs(value);
        const joint=({leftWrist:'lWrist',rightWrist:'rWrist',leftLowerArm:'lElbow',rightLowerArm:'rElbow',leftUpperArm:'lShoulder',rightUpperArm:'rShoulder'} as const)[key];
        p.joints[joint]=key.includes('Wrist')?-value:value;
        if(key==='leftUpperArm')p.leftUpperSigned=value;if(key==='rightUpperArm')p.rightUpperSigned=value;
        quality[key]={source:'manual',review:key.includes('Wrist'),reason:key.includes('Wrist')?'Assessor-confirmed bend; deviation/twist still unverified':'Assessor-confirmed static angle'};
      }
    }
    // Length consistency is a separate diagnostic. Do not replace raw angles
    // or erase demanding postures on a length anomaly; mark dependent evidence.
    if(evidence.skeletal){
      for(const [key,q] of Object.entries(quality)){
        if(q.source==='manual')continue;
        const reason=skeletalReviewReason(evidence.skeletal,key);
        if(reason)quality[key]={...q,review:true,reason:q.reason+'; '+reason};
      }
    }
    p.wr=Math.max(rawAngles.leftWrist,rawAngles.rightWrist);
    p.ua=Math.max(rawAngles.leftUpperArm,rawAngles.rightUpperArm);
    p.la=(rawAngles.leftLowerArm+rawAngles.rightLowerArm)/2;
    p.wrBent=false;
    // Evaluate each arm separately; don't treat elbow height as a shrug.
    // Unverified worksheet modifiers are explored in a conditional range.
    p.independentSides=true;
    p.shoulderRaised=false;
  }
  if (!Number.isFinite(avgConfidence) || avgConfidence < 0.3) return null; // not enough body visible

  // Validate the actual pose before scoring. Task-specific expected ranges
  // must never constrain genuine measured postures.
  const { angles, lowConfidence } = validateAngles(rawAngles, motionProfile);
  // Never score a pose from raw angles while displaying clamped angles.
  // Exclude invalid samples and count them as missing coverage instead.
  if (lowConfidence) return null;
  const effectiveConfidence = avgConfidence;

  const rula = calcRULA(angles, task, effectiveConfidence);
  const reba = calcREBA(angles, task, effectiveConfidence);
  if(quality && angles._p2s){
    const range=conditionalScoreRange(angles._p2s,task,quality);
    rula.reviewRange=range.rula;reba.reviewRange=range.reba;
  }
  const niosh = calcNIOSH(task, effectiveConfidence);
  const rsi = calcRSI(angles, task, effectiveConfidence);
  // RSI posture and exertion are independently assessor-supplied; CV visibility is not an RSI input.
  const { overallRisk, overallScore } = aggregateRisk([rula, reba, niosh, rsi]);

  const q=evidence?.skeletal;
  const projection=q?projectStableLimbs(smoothedLandmarks,q):undefined;
  const fit=q?fitObservedLimbs(smoothedLandmarks,q):undefined;
  return {
    timestamp: Date.now(),
    rula, reba, niosh, rsi,
    angles, overallRisk, overallScore, jointEvidence:quality,segmentAngles:rawSegments,
    geometryLandmarks:segments?smoothedLandmarks.map(l=>({...l,visibility:l.visibility??0})):undefined,
    skeletalQuality:q?{phase:q.phase,flagged:q.flagged,severe:q.severe,references:q.references,edges:q.edges,projection:projection?{applied:projection.applied,maximumDisplacement:projection.maximumDisplacement}:undefined,fit:fit&&fit.applied.length?{applied:fit.applied,maximumDisplacement:fit.maximumDisplacement,angles:measureSegments(fit.points)}:undefined}:undefined,
  };
}

// ─── RISK COLOR HELPERS───────────────────────────────────────────────────────
export function riskColor(level: RiskLevel): string {
  const map: Record<RiskLevel, string> = {
    negligible: '#16A34A',
    low: '#22C55E',
    medium: '#D97706',
    high: '#DC2626',
    'very-high': '#991B1B',
  };
  return map[level];
}

export function riskBgClass(level: RiskLevel): string {
  const map: Record<RiskLevel, string> = {
    negligible: 'bg-green-100 text-green-800 border-green-200',
    low: 'bg-green-100 text-green-800 border-green-200',
    medium: 'bg-amber-100 text-amber-800 border-amber-200',
    high: 'bg-red-100 text-red-800 border-red-200',
    'very-high': 'bg-red-200 text-red-900 border-red-300',
  };
  return map[level];
}

export function riskLabel(level: RiskLevel): string {
  const map: Record<RiskLevel, string> = {
    negligible: 'Negligible', low: 'Low', medium: 'Medium', high: 'High', 'very-high': 'Very High',
  };
  return map[level];
}

// ─── CORRECTIVE ACTIONS ──────────────────────────────────────────────────────
export type ActionPriority = 'critical' | 'high' | 'medium' | 'low';
export type ActionStatus = 'open' | 'in-progress' | 'completed' | 'verified';

export interface CorrectiveAction {
  id: string;
  description: string;
  category: 'engineering' | 'administrative' | 'ppe' | 'training';
  priority: ActionPriority;
  status: ActionStatus;
  owner?: string;
  dueDate?: string;
  completedDate?: string;
  notes?: string;
  riskDriver: string; // which body region / score drove this
}

// ─── BODY REGION RISK ────────────────────────────────────────────────────────
export interface BodyRegionRisk {
  region: string;
  score: number;     // 0–10
  riskLevel: RiskLevel;
  primaryAngles: string; // e.g. "Flexion: 35°"
}

// ─── SESSION STORAGE ─────────────────────────────────────────────────────────
export type SessionSource = 'camera' | 'video-upload';

export interface SessionRecord {
  id: string;
  taskName: string;
  date: string;
  duration: number; // seconds
  snapshots: ErgoSnapshot[];
  avgRula: number;
  avgReba: number;
  avgNiosh: number;
  avgRsi: number;
  /** Peak integer RULA score (worst single frame) — the methodologically correct headline score */
  peakRula: number;
  /** Peak integer REBA score (worst single frame) — the methodologically correct headline score */
  peakReba: number;
  /** Index into snapshots[] of the peak RULA frame */
  peakRulaFrame: number;
  /** Index into snapshots[] of the peak REBA frame */
  peakRebaFrame: number;
  /** Percentage of frames in high or very-high risk (REBA ≥8) */
  timeInHighRiskPct: number;
  peakRisk: RiskLevel;
  taskProfile: TaskProfile;
  // New fields
  source: SessionSource;
  assessor?: string;
  department?: string;
  location?: string;
  notes?: string;
  actions: CorrectiveAction[];
  bodyRegions: BodyRegionRisk[];
  recommendations: string[];
  /** ID of a previous session this is a reassessment of */
  baselineSessionId?: string;
  /** Thumbnail data URL from a key frame */
  thumbnailDataUrl?: string;
  /** Object URL of the original video file — for replay with skeleton overlay */
  videoUrl?: string;
  /** Average joint angles across all snapshots */
  avgAngles?: Record<string, number>;
  /**
   * FIX 3: Joint angles from the peak-posture frame (the frame that produced the
   * peak RULA score). These are the authoritative angles that justify the headline
   * score. Recommendations and corrective actions are derived from this frame.
   * Source: snapshots[peakRulaFrame].angles
   */
  peakAngles?: Record<string, number>;
  /** Frame index (within snapshots[]) that peakAngles was taken from */
  peakAnglesFrame?: number;
  /**
   * Number of frames where the plausibility guard clamped at least one joint angle.
   * Used for the Tracking Quality indicator in the session report header.
   * A high ratio (clampedFrames / snapshots.length) suggests unreliable tracking.
   */
  clampedFrames: number;
  /**
   * Sustained peak RULA score — the highest RULA score that was maintained for
   * at least 3 consecutive frames. Filters out single-frame spikes caused by
   * tracking artifacts. More actionable than the absolute peak for intervention planning.
   */
  sustainedPeakRula: number | null;
  /**
   * Sustained peak REBA score — the highest REBA score maintained for ≥3 consecutive
   * frames. Same rationale as sustainedPeakRula.
   */
  sustainedPeakReba: number | null;
  /**
   * Motion profile key used for this session's plausibility guard and tracking
   * quality thresholds. Persisted so the PDF badge is always reproducible.
   */
  motionProfileKey: MotionProfileKey;
  /**
   * Computed tracking quality label using the profile-specific thresholds.
   * 'good' | 'fair' | 'poor' — persisted so the PDF badge is always reproducible.
   */
  trackingQuality: 'good' | 'fair' | 'poor';
  /** Versioned knee convention. Older unmarked records require reassessment. */
  kneeConvention?: 'flexion-v1';
  attemptedSamples?: number;
  trackingCoveragePct?: number;
  /** True only when the thumbnail was captured synchronously with peak RULA. */
  peakThumbnailVerified?: boolean;
  analysisVersion?: 'field-qa-v3'|'field-qa-v4'|'field-qa-v5'|'field-qa-v6'|'field-qa-v7'|'field-qa-v8'|'release-rc1';
  /** Conditional peak sensitivity to selected unresolved inputs, not statistical bounds. */
  scoreReview?: {rula:[number,number];reba:[number,number];reviewSamples:number;handMatches:{left:number;right:number};sampleCount:number};
  exposure?: ExposureSummary;
  skeletalSummary?: {samples:number;ready:number;flagged:number;severe:number;references:CalibrationProfile;byEdge:Partial<Record<Edge,number>>};
  provisional?: boolean;
  trackingDiagnostics?: {attempts:number; detected:number; lowVisibility:number; rejected:number; inferenceErrors:number; lastInvalid:string; lastError:string};
}

// ─── BODY REGION RISK BUILDER ────────────────────────────────────────────────
export function buildBodyRegions(snapshots: ErgoSnapshot[], task?: TaskProfile): BodyRegionRisk[] {
  if (!snapshots.length) return [];
  const avgA = (fn: (s: ErgoSnapshot) => number) =>
    snapshots.reduce((s, x) => s + fn(x), 0) / snapshots.length;

  const score = (raw: number, max: number) => Math.min(10, Math.round((raw / max) * 10 * 10) / 10);
  const rl = (s: number): RiskLevel => s >= 8 ? 'very-high' : s >= 6 ? 'high' : s >= 4 ? 'medium' : s >= 2 ? 'low' : 'negligible';

  const neckFlex = avgA(s => s.angles.neckFlexion);
  const trunkFlex = avgA(s => s.angles.trunkFlexion);
  const trunkRot = avgA(s => s.angles.trunkRotation);
  const lUA = avgA(s => s.angles.leftUpperArm);
  const rUA = avgA(s => s.angles.rightUpperArm);
  const lLA = avgA(s => s.angles.leftLowerArm);
  const rLA = avgA(s => s.angles.rightLowerArm);
  const lWr = avgA(s => s.angles.leftWrist);
  const rWr = avgA(s => s.angles.rightWrist);
  const knee = avgA(s => Math.max(s.angles.leftKnee, s.angles.rightKnee));
  const hip = avgA(s => s.angles.hipFlexion);

  const regions: BodyRegionRisk[] = [
    { region: 'Neck',        score: score(neckFlex, 45),          riskLevel: rl(score(neckFlex, 45)),          primaryAngles: `Flexion: ${neckFlex.toFixed(1)}°` },
    { region: 'Upper Back',  score: score(trunkFlex, 90),         riskLevel: rl(score(trunkFlex, 90)),         primaryAngles: `Flexion: ${trunkFlex.toFixed(1)}°` },
    { region: 'Lower Back',  score: score(trunkRot + trunkFlex * 0.5, 90), riskLevel: rl(score(trunkRot + trunkFlex * 0.5, 90)), primaryAngles: `Rotation: ${trunkRot.toFixed(1)}°` },
    { region: 'L. Shoulder', score: score(lUA, 90),               riskLevel: rl(score(lUA, 90)),               primaryAngles: `Elevation: ${lUA.toFixed(1)}°` },
    { region: 'R. Shoulder', score: score(rUA, 90),               riskLevel: rl(score(rUA, 90)),               primaryAngles: `Elevation: ${rUA.toFixed(1)}°` },
    { region: 'L. Elbow',    score: score(Math.abs(lLA - 90), 90), riskLevel: rl(score(Math.abs(lLA - 90), 90)), primaryAngles: `Angle: ${lLA.toFixed(1)}°` },
    { region: 'R. Elbow',    score: score(Math.abs(rLA - 90), 90), riskLevel: rl(score(Math.abs(rLA - 90), 90)), primaryAngles: `Angle: ${rLA.toFixed(1)}°` },
    { region: 'L. Wrist',    score: score(lWr, 40),               riskLevel: rl(score(lWr, 40)),               primaryAngles: `Estimated bend: ${lWr.toFixed(1)}°` },
    { region: 'R. Wrist',    score: score(rWr, 40),               riskLevel: rl(score(rWr, 40)),               primaryAngles: `Estimated bend: ${rWr.toFixed(1)}°` },
    { region: 'Hips',        score: score(hip, 90),               riskLevel: rl(score(hip, 90)),               primaryAngles: `Flexion: ${hip.toFixed(1)}°` },
    { region: 'Knees',       score: score(knee, 90), riskLevel: rl(score(knee, 90)), primaryAngles: `Bend: ${knee.toFixed(1)}°` },
  ];
  // Heuristic posture indicators: omit context-inappropriate bars, not actual angles.
  const needsReview=(key:string)=>snapshots.some(s=>s.jointEvidence?.[key]?.review);
  return regions.filter(r => !(r.region==='L. Elbow' && needsReview('leftLowerArm')) && !(r.region==='R. Elbow' && needsReview('rightLowerArm')) && !(r.region==='L. Wrist' && needsReview('leftWrist')) && !(r.region==='R. Wrist' && needsReview('rightWrist')) && !(r.region==='Neck' && needsReview('neckFlexion')) && !(r.region==='L. Shoulder' && (needsReview('leftUpperArm')||needsReview('leftShoulderAbduction'))) && !(r.region==='R. Shoulder' && (needsReview('rightUpperArm')||needsReview('rightShoulderAbduction'))) && !(r.region==='Knees' && (needsReview('leftKnee')||needsReview('rightKnee'))) && !(r.region==='Hips' && needsReview('hipFlexion')) && !(r.region.endsWith('Back') && (needsReview('trunkFlexion')||needsReview('trunkLateral')||needsReview('trunkRotation'))) && !(task?.seatedSupport && (r.region === 'Knees' || r.region === 'Hips')) && !(task && task.loadWeight === 0 && task.repRate <= 1 && r.region.endsWith('Elbow'))).sort((a,b) => b.score-a.score);
}

// ─── AI RECOMMENDATIONS GENERATOR ────────────────────────────────────────────
/**
 * FIX 3: generateRecommendations now accepts a single peak-posture snapshot
 * (the frame that produced the peak RULA score) in addition to the full snapshot
 * array. When peakSnapshot is provided, joint-angle thresholds are evaluated
 * against the peak-frame angles, and recommendation text references that frame
 * explicitly (e.g. "at peak posture") rather than "averaged".
 *
 * The full snapshots array is still used for task-level metrics (repRate, NIOSH)
 * and for the fallback path when no peak snapshot is available.
 */
export function generateRecommendations(
  snapshots: ErgoSnapshot[],
  task: TaskProfile,
  peakSnapshot?: ErgoSnapshot,
): string[] {
  if (!snapshots.length) return [];
  const recs: string[] = [];

  // Use peak-frame angles when available; fall back to clip averages
  const usePeak = !!peakSnapshot;
  const angles = peakSnapshot?.angles;

  const avgA = (fn: (s: ErgoSnapshot) => number) =>
    snapshots.reduce((s, x) => s + fn(x), 0) / snapshots.length;

  const neckFlex  = angles ? angles.neckFlexion  : avgA(s => s.angles.neckFlexion);
  const trunkFlex = angles ? angles.trunkFlexion : avgA(s => s.angles.trunkFlexion);
  const trunkRot  = angles ? angles.trunkRotation : avgA(s => s.angles.trunkRotation);
  const maxUA     = angles ? Math.max(angles.leftUpperArm, angles.rightUpperArm) : avgA(s => Math.max(s.angles.leftUpperArm, s.angles.rightUpperArm));
  const maxWr     = angles ? Math.max(angles.leftWrist, angles.rightWrist) : avgA(s => Math.max(s.angles.leftWrist, s.angles.rightWrist));

  // For score-level recommendations, use peak scores (not averages)
  const peakRula = peakSnapshot ? peakSnapshot.rula.score : avgA(s => s.rula.score);
  const peakReba = snapshots.reduce((max,s)=>Math.max(max,s.reba.score),0);

  const nioshResult=calcNIOSH(task,1);

  const qualifier = usePeak ? 'at peak posture' : 'on average';

  const signedNeck=angles?._p2s?.neckRelativeSigned;
  if(neckFlex>20 || (signedNeck!==undefined && signedNeck < -2)) recs.push(`Estimated neck angle ${qualifier}: ${neckFlex.toFixed(0)}°${signedNeck===undefined?' (direction unverified)':signedNeck < -2?' toward extension':' toward flexion'}. Verify head and trunk alignment before choosing viewing or working height.`);
  if (trunkFlex > 20) recs.push(`Trunk flexion ${qualifier}: ${trunkFlex.toFixed(0)}°. Adjust workstation height to allow an upright posture. Consider a height-adjustable table.`);
  if (trunkRot > 15) recs.push(`Trunk rotation ${qualifier}: ${trunkRot.toFixed(0)}°. Reposition materials to the front of the worker to eliminate twisting.`);
  if (maxUA > 45) recs.push(`Upper-arm angle relative to torso ${qualifier}: ${maxUA.toFixed(0)}°. Verify reach direction and support; select work height based on whether the reach is upward, forward or downward.`);
  if (maxWr > 15) recs.push(`Estimated wrist bend ${qualifier}: ${maxWr.toFixed(0)}°. Verify hand landmarks and wrist direction manually before recommending changes; pose-only landmarks cannot establish deviation or twist.`);
  if (task.repRate > 10) recs.push(`Repetition rate of ${task.repRate} reps/min is high. Introduce job rotation every 30–60 minutes to distribute exposure.`);
  if (task.loadWeight > 15) recs.push(`Review handling of the ${task.loadWeight} kg load, reach, frequency, grip and mechanical assistance.`);
  if (!nioshResult.notApplicable && nioshResult.score > 1) recs.push(`Estimated NIOSH Lifting Index of ${nioshResult.score.toFixed(2)}; verify applicability and inputs before selecting controls.`);
  if (nioshResult.notApplicable && (task.loadWeight>0 || task.rnle)) recs.push('Verify lifting equation applicability and measured inputs; no valid lifting index is available.');
  if (peakRula >= 5) recs.push(`Peak RULA score of ${peakRula} requires prompt investigation. Conduct a detailed ergonomics review with a qualified ergonomist.`);
  if (peakReba >= 8) recs.push(`Peak REBA score of ${peakReba} indicates high whole-body risk. Prioritize engineering controls before administrative measures.`);
  if (task.duration === 'long' && task.repRate > 4) recs.push('Long-duration repetitive task. Schedule mandatory micro-breaks every 20–30 minutes and provide stretching guidance.');

  if (recs.length === 0) recs.push('No additional posture flags from accepted samples. This does not establish task safety; verify actual exposure and task conditions.');
  return recs;
}

// ─── AUTO-GENERATE CORRECTIVE ACTIONS ────────────────────────────────────────────
// FIX 3: generateActions now accepts an optional peakSnapshot so that action
// descriptions reference peak-posture angles, not clip averages.
export function generateActions(snapshots: ErgoSnapshot[], task: TaskProfile, peakSnapshot?: ErgoSnapshot): CorrectiveAction[] {
  const recs = generateRecommendations(snapshots, task, peakSnapshot);
  // Use peak scores for priority determination (not averages)
  const peakRula = peakSnapshot ? peakSnapshot.rula.score : (snapshots.length ? Math.max(...snapshots.map(s => s.rula.score)) : 0);
  const peakReba = snapshots.reduce((max,s)=>Math.max(max,s.reba.score),0);

  return recs.map((rec, i) => ({
    id: `ACT-${Date.now().toString(36).toUpperCase()}-${i}`,
    description: rec,
    category: rec.includes('mechanical') || rec.includes('height') || rec.includes('tool') ? 'engineering' :
               rec.includes('rotation') || rec.includes('break') ? 'administrative' : 'engineering',
    priority: rec.startsWith('Peak RULA') ? (peakRula >= 7 ? 'critical' : 'high') : rec.startsWith('Peak REBA') ? (peakReba >= 11 ? 'critical' : 'high') : 'medium',
    status: 'open',
    riskDriver: rec.split('.')[0],
  }));
}
export function summarizeSession(
  snapshots: ErgoSnapshot[],
  task: TaskProfile,
  durationSec: number,
  source: SessionSource = 'camera',
  meta?: { assessor?: string; department?: string; location?: string; notes?: string; thumbnailDataUrl?: string; motionProfileKey?: MotionProfileKey; attemptedSamples?: number; peakThumbnailVerified?: boolean; trackingDiagnostics?: SessionRecord['trackingDiagnostics']; exposureDurationSec?:number; sampleRate?:number },
): SessionRecord {
  // Preserve genuine transient demanding postures; do not delete statistical score outliers.
  const filteredSnapshots = snapshots;
  const exposure=source==='video-upload'&&meta?.sampleRate&&meta.exposureDurationSec!==undefined?summarizeExposure(snapshots,meta.exposureDurationSec,meta.sampleRate):undefined;
  const avg = (fn: (s: ErgoSnapshot) => number) =>
    filteredSnapshots.length ? filteredSnapshots.reduce((s, x) => s + fn(x), 0) / filteredSnapshots.length : 0;

  const peakRisk = snapshots.reduce<RiskLevel>((max, s) => {
    return RISK_ORDER.indexOf(s.overallRisk) > RISK_ORDER.indexOf(max) ? s.overallRisk : max;
  }, 'negligible');

  // Peak integer scores — the methodologically correct headline scores for RULA/REBA
  // (ordinal scales must not be averaged; peak worst-frame is the standard reporting value).
  //
  // IMPORTANT: peaks are computed over the FULL snapshots array, NOT the
  // outlier-filtered set. A std-dev outlier filter cannot distinguish a genuine
  // brief high-risk posture (exactly the moment ergonomics cares about) from a
  // tracking glitch, so filtering here would silently discard real peaks. Single-
  // frame tracking artifacts are handled instead by (a) the anatomical plausibility
  // guard in computeSnapshot and (b) the sustainedPeak metric below, which requires
  // a posture to persist across frames. Computing the peak and its frame index from
  // the full array also keeps peakRulaFrame a valid index into the stored snapshot
  // sequence (the filtered array is re-indexed, which previously made the report
  // reference the wrong frame).
  let peakRulaScore = 0;
  let peakRebaScore = 0;
  let peakRulaFrame = 0;
  let peakRebaFrame = 0;
  snapshots.forEach((s, i) => {
    if (s.rula.score > peakRulaScore) { peakRulaScore = s.rula.score; peakRulaFrame = i; }
    if (s.reba.score > peakRebaScore) { peakRebaScore = s.reba.score; peakRebaFrame = i; }
  });
  const timeInHighRiskPct = snapshots.length
    ? Math.round(snapshots.filter(s => s.rula.score >=5 || s.reba.score >= 8).length / snapshots.length * 100)
    : 0;

  // Tracking quality: count low-confidence accepted samples and missing samples.
  // computeSnapshot caps confidence to LOW_CONFIDENCE_FRAME_THRESHOLD (0.55) when
  // any joint was implausible. Count over ALL frames analyzed (not the filtered
  // set) so the quality metric reflects the real session.
  const clampedFrames = snapshots.filter(
    s => s.rula.confidence <= LOW_CONFIDENCE_FRAME_THRESHOLD ||
         s.reba.confidence <= LOW_CONFIDENCE_FRAME_THRESHOLD
  ).length;

  // ── Resolve motion profile and tracking quality thresholds ───────────────
  const motionProfileKey: MotionProfileKey = meta?.motionProfileKey
    ?? inferMotionProfile(task.taskName);
  const resolvedProfile = MOTION_PROFILES[motionProfileKey];
  const attemptedSamples = Math.max(snapshots.length, meta?.attemptedSamples ?? snapshots.length);
  const trackingCoveragePct = attemptedSamples ? Math.round(100 * snapshots.length / attemptedSamples) : 0;
  const clampRatio = attemptedSamples > 0
    ? (clampedFrames + attemptedSamples - snapshots.length) / attemptedSamples
    : 1;
  const trackingQuality: 'good' | 'fair' | 'poor' =
    clampRatio < resolvedProfile.trackingGood ? 'good'
    : clampRatio < resolvedProfile.trackingFair ? 'fair'
    : 'poor';

  // ── Sustained peak scores (≥3 consecutive frames at that level) ──────────
  // Sliding-window: find the highest score that appears in any run of ≥3
  // consecutive frames. Falls back to the absolute peak if no run exists.
  function sustainedPeak(scores: number[]): number | null {
    if (scores.length < 3) return null;
    let best = 0;
    for (let i = 0; i <= scores.length - 3; i++) {
      const maxGap = source === 'camera' ? 3000 : 500;
      const consecutive=(a:ErgoSnapshot,b:ErgoSnapshot)=>{
        const gap=b.timestamp-a.timestamp;
        return gap>0 && gap<=maxGap && (a.sampleIndex===undefined || b.sampleIndex===undefined || b.sampleIndex===a.sampleIndex+1);
      };
      if(!consecutive(snapshots[i],snapshots[i+1]) || !consecutive(snapshots[i+1],snapshots[i+2])) continue;
      const window = [scores[i], scores[i + 1], scores[i + 2]];
      const windowMin = Math.min(...window);
      if (windowMin > best) best = windowMin;
    }
    // If no 3-frame run found (all windows have variance), fall back to absolute peak
    return best>0 ? best : null;
  }
  const sustainedPeakRula = sustainedPeak(snapshots.map(s => s.rula.score));
  const sustainedPeakReba = sustainedPeak(snapshots.map(s => s.reba.score));
  const reviewed=snapshots.filter(s=>s.jointEvidence);
  const maxBound=(method:'rula'|'reba',i:0|1)=>snapshots.reduce((m,s)=>Math.max(m,s[method].reviewRange?.[i]??s[method].score),0);
  const scoreReview=reviewed.length ? {rula:[maxBound('rula',0),maxBound('rula',1)] as [number,number],reba:[maxBound('reba',0),maxBound('reba',1)] as [number,number],reviewSamples:reviewed.filter(s=>Object.values(s.jointEvidence??{}).some(q=>q.review)).length,handMatches:{left:reviewed.filter(s=>s.jointEvidence?.leftWrist?.source==='hand').length,right:reviewed.filter(s=>s.jointEvidence?.rightWrist?.source==='hand').length},sampleCount:reviewed.length} : undefined;

  const calibrated=snapshots.filter(s=>s.skeletalQuality);
  const skeletalSummary:SessionRecord['skeletalSummary']=calibrated.length?{samples:calibrated.length,ready:calibrated.filter(s=>s.skeletalQuality?.phase==='ready').length,flagged:calibrated.filter(s=>s.skeletalQuality!.flagged.length>0).length,severe:calibrated.filter(s=>s.skeletalQuality!.severe.length>0).length,references:calibrated[calibrated.length-1].skeletalQuality?.references??{},byEdge:calibrated.reduce<Partial<Record<Edge,number>>>((acc,s)=>{for(const k of s.skeletalQuality!.flagged)acc[k]=(acc[k]??0)+1;return acc;},{})}:undefined;
  return {
    id: `ERG-${Date.now().toString(36).toUpperCase()}-${Math.random().toString(36).slice(2,8).toUpperCase()}`,
    taskName: task.taskName,
    date: new Date().toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' }),
    duration: durationSec,
    snapshots:snapshots.map((s,i)=>i===peakRulaFrame||i===peakRebaFrame?s:{...s,geometryLandmarks:undefined,skeletalQuality:s.skeletalQuality?{phase:s.skeletalQuality.phase,flagged:s.skeletalQuality.flagged,severe:s.skeletalQuality.severe}:undefined}),
    avgRula: Math.round(avg(s => s.rula.score) * 10) / 10,
    avgReba: Math.round(avg(s => s.reba.score) * 10) / 10,
    avgNiosh: calcNIOSH(task,1).score,
    avgRsi: snapshots[0]?.rsi.score??0,
    peakRula: peakRulaScore,
    peakReba: peakRebaScore,
    peakRulaFrame,
    peakRebaFrame,
    timeInHighRiskPct:exposure&&exposure.observedSec>0?Math.round(100*exposure.highCandidateSec/exposure.observedSec):timeInHighRiskPct,
    exposure,
    peakRisk,
    taskProfile: task,
    source,
    assessor: meta?.assessor,
    department: meta?.department,
    location: meta?.location,
    notes: meta?.notes,
    thumbnailDataUrl: meta?.thumbnailDataUrl,
    // FIX 3: Pass the peak RULA snapshot so recommendations and actions reference
    // the worst-posture frame, not clip averages.
    actions: trackingQuality === 'poor' || trackingCoveragePct < 80 || !!scoreReview
      ? [{id:'ACT-'+Date.now().toString(36)+'-verify',description:scoreReview?'Verify joint evidence and RULA/REBA worksheet inputs; estimated scores are provisional. Independently investigate observed demanding postures.':'Review source footage and rerun analysis; incomplete coverage prevents definitive corrective actions. Investigate observed high-risk postures independently.',category:'administrative',priority:'high',status:'open',riskDriver:scoreReview?'Unverified measurement / worksheet inputs':'Incomplete tracking'}]
      : generateActions(snapshots,task,snapshots[peakRulaFrame]),
    bodyRegions: buildBodyRegions(filteredSnapshots,task),
    recommendations: trackingQuality === 'poor' || trackingCoveragePct < 80 || !!scoreReview
      ? [scoreReview?'Provisional screening: verify wrist plane/twist, head orientation, support, shoulder adjustments, load and activity before selecting controls. Investigate demanding postures independently.':'Provisional assessment: review source footage and repeat analysis. Missing samples may contain additional risk; investigate observed high-risk posture independently.']
      : generateRecommendations(snapshots,task,snapshots[peakRulaFrame]),
    avgAngles: snapshots.length ? {
      neckFlexion: Math.round(avg(s => s.angles.neckFlexion) * 10) / 10,
      trunkFlexion: Math.round(avg(s => s.angles.trunkFlexion) * 10) / 10,
      leftUpperArm: Math.round(avg(s => s.angles.leftUpperArm) * 10) / 10,
      rightUpperArm: Math.round(avg(s => s.angles.rightUpperArm) * 10) / 10,
      leftLowerArm: Math.round(avg(s => s.angles.leftLowerArm)*10)/10,
      rightLowerArm: Math.round(avg(s => s.angles.rightLowerArm)*10)/10,
      leftWrist: Math.round(avg(s => s.angles.leftWrist) * 10) / 10,
      rightWrist: Math.round(avg(s => s.angles.rightWrist) * 10) / 10,
      hipFlexion: Math.round(avg(s => s.angles.hipFlexion) * 10) / 10,
      leftKnee: Math.round(avg(s => s.angles.leftKnee) * 10) / 10,
      rightKnee: Math.round(avg(s => s.angles.rightKnee) * 10) / 10,
    } : undefined,
    // FIX 3: Store the peak-frame angles separately so the report can display them
    // as the authoritative evidence for the headline score.
    peakAngles: snapshots.length ? {
      neckFlexion:   Math.round((snapshots[peakRulaFrame]?.angles.neckFlexion   ?? 0) * 10) / 10,
      trunkFlexion:  Math.round((snapshots[peakRulaFrame]?.angles.trunkFlexion  ?? 0) * 10) / 10,
      leftUpperArm:  Math.round((snapshots[peakRulaFrame]?.angles.leftUpperArm  ?? 0) * 10) / 10,
      rightUpperArm: Math.round((snapshots[peakRulaFrame]?.angles.rightUpperArm ?? 0) * 10) / 10,
      leftLowerArm: Math.round(snapshots[peakRulaFrame].angles.leftLowerArm*10)/10,
      rightLowerArm: Math.round(snapshots[peakRulaFrame].angles.rightLowerArm*10)/10,
      ...(snapshots[peakRulaFrame].angles._p2s?.trunkPitchSigned!==undefined?{trunkPitchSigned:snapshots[peakRulaFrame].angles._p2s!.trunkPitchSigned!}:{}),
      ...(snapshots[peakRulaFrame].angles._p2s?.leftUpperSigned!==undefined?{leftUpperSigned:snapshots[peakRulaFrame].angles._p2s!.leftUpperSigned!}:{}),
      ...(snapshots[peakRulaFrame].angles._p2s?.rightUpperSigned!==undefined?{rightUpperSigned:snapshots[peakRulaFrame].angles._p2s!.rightUpperSigned!}:{}),
      ...(snapshots[peakRulaFrame].angles._p2s?.headTwistSigned!==undefined?{headTwistSigned:snapshots[peakRulaFrame].angles._p2s!.headTwistSigned!}:{}),
      ...(snapshots[peakRulaFrame].angles._p2s?.headPitchVertical !== undefined ? {headPitchVertical:Math.round(snapshots[peakRulaFrame].angles._p2s!.headPitchVertical!*10)/10}:{}),
      ...(snapshots[peakRulaFrame].angles._p2s?.headPitchRelative !== undefined ? {headPitchRelative:Math.round(snapshots[peakRulaFrame].angles._p2s!.headPitchRelative!*10)/10}:{}),
      ...(snapshots[peakRulaFrame].angles._p2s?.neckVertical !== undefined ? {neckVertical: Math.round(snapshots[peakRulaFrame].angles._p2s!.neckVertical!*10)/10} : {}),
      ...(snapshots[peakRulaFrame].angles._p2s?.neckRelativeSigned !== undefined ? {neckRelativeSigned: Math.round(snapshots[peakRulaFrame].angles._p2s!.neckRelativeSigned!*10)/10} : {}),
      leftWrist:     Math.round((snapshots[peakRulaFrame]?.angles.leftWrist     ?? 0) * 10) / 10,
      rightWrist:    Math.round((snapshots[peakRulaFrame]?.angles.rightWrist    ?? 0) * 10) / 10,
      hipFlexion:    Math.round((snapshots[peakRulaFrame]?.angles.hipFlexion    ?? 0) * 10) / 10,
      leftKnee:      Math.round((snapshots[peakRulaFrame]?.angles.leftKnee      ?? 0) * 10) / 10,
      rightKnee:     Math.round((snapshots[peakRulaFrame]?.angles.rightKnee     ?? 0) * 10) / 10,
    } : undefined,
    peakAnglesFrame: peakRulaFrame,
    clampedFrames,
    sustainedPeakRula,
    sustainedPeakReba,
    motionProfileKey,
    trackingQuality,
    kneeConvention: 'flexion-v1', attemptedSamples, trackingCoveragePct,
    analysisVersion: exposure?'release-rc1':calibrated.length?'field-qa-v8':snapshots.some(s=>s.segmentAngles)?'field-qa-v7':'field-qa-v6', scoreReview, skeletalSummary, provisional: true,
    trackingDiagnostics: meta?.trackingDiagnostics,
    peakThumbnailVerified: meta?.peakThumbnailVerified,
  };
}

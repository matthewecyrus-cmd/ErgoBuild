/** Uploaded video analysis: sequential, independent full-model inference at a fixed 3 Hz grid. Each sample uses the actual decoded image; decoding/inference failures are counted as missing coverage. */
import { useRef, useState, useCallback, useContext, useEffect, startTransition } from 'react';
import { useLocation } from 'wouter';
import {
  Upload, Film, Play, CheckCircle2, AlertCircle,
  Settings2, ChevronRight, X, FileVideo, ChevronDown, ChevronUp,
  Pause, Square, StopCircle, ShieldAlert, Eye, Ruler, User
} from 'lucide-react';
import { RnleInputs } from '@/components/RnleInputs';
import { WorksheetInputs } from '@/components/WorksheetInputs';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Slider } from '@/components/ui/slider';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { toast } from 'sonner';
import { useSession, SessionContext } from '@/contexts/SessionContext';
import { SegmentCalibration } from '@/lib/skeletal-calibration';
import { computeSnapshot, riskLabel, summarizeSession, extractAngles, resetAngleState, normalizeMediaPipeWorld, validateAngles, MOTION_PROFILES, inferMotionProfile } from '@/lib/ergo-engine';
import type { TaskProfile, ErgoSnapshot, SessionSource, SessionRecord, BodyAngles, MotionProfileKey } from '@/lib/ergo-engine';
import {workspaceDefaults} from '@/lib/workspace-settings';
import { saveVideo } from '@/lib/video-store';
import { sampleCount, sampleTime, seekDecodedFrame } from '@/lib/video-sampling';
import {matchHands,validManual,type ManualAngles,type HandMeasurement,type Side} from '@/lib/joint-evidence';

const MEDIAPIPE_CDN = '/mediapipe/wasm';
const MODEL_URL = '/mediapipe/models/pose_landmarker_full.task';
const HAND_MODEL_URL = '/mediapipe/models/hand_landmarker.task';

type AnalysisState = 'idle' | 'loading-model' | 'analyzing' | 'done' | 'error';

// ─── Skeleton colors ──────────────────────────────────────────────────────────
const CYAN = '#06b6d4';
const C_GREEN  = '#22c55e';
const C_YELLOW = '#eab308';
const C_ORANGE = '#f97316';
const C_RED    = '#ef4444';

function angleToColor(angle: number, thresholds: [number, number, number]): string {
  const [t1, t2, t3] = thresholds;
  if (angle > t3) return C_RED;
  if (angle > t2) return C_ORANGE;
  if (angle > t1) return C_YELLOW;
  return C_GREEN;
}

function getSegmentColors(angles: BodyAngles) {
  return {
    neck:     angleToColor(Math.abs(angles.neckFlexion),   [10, 20, 30]),
    trunk:    angleToColor(Math.abs(angles.trunkFlexion),  [5,  20, 60]),
    upperArm: angleToColor(Math.max(angles.leftUpperArm, angles.rightUpperArm), [20, 45, 90]),
    lowerArm: (() => {
      const worst = (a: number) => {
        const d = Math.abs(a - 80); // 80° is optimal
        return d > 50 ? C_RED : d > 30 ? C_ORANGE : d > 15 ? C_YELLOW : C_GREEN;
      };
      const scores = [C_GREEN, C_YELLOW, C_ORANGE, C_RED];
      const li = scores.indexOf(worst(angles.leftLowerArm));
      const ri = scores.indexOf(worst(angles.rightLowerArm));
      return scores[Math.max(li, ri)];
    })(),
    wrist:    angleToColor(Math.max(angles.leftWrist, angles.rightWrist), [8, 15, 30]),
    legs:     (() => {
      return angleToColor(Math.max(angles.leftKnee, angles.rightKnee), [10, 30, 60]);
    })(),
  };
}

type SegColors = ReturnType<typeof getSegmentColors>;

// ─── Skeleton connections ─────────────────────────────────────────────────────
type Seg = keyof SegColors;
interface Conn { a: number; b: number; seg: Seg }

const CONNECTIONS: Conn[] = [
  // Neck / head
  { a:0,  b:11, seg:'neck' },   { a:0,  b:12, seg:'neck' },
  { a:7,  b:11, seg:'neck' },   { a:8,  b:12, seg:'neck' }, // ear-shoulder
  // Torso
  { a:11, b:12, seg:'trunk' },  { a:11, b:23, seg:'trunk' },
  { a:12, b:24, seg:'trunk' },  { a:23, b:24, seg:'trunk' },
  // Upper arms
  { a:11, b:13, seg:'upperArm' }, { a:12, b:14, seg:'upperArm' },
  // Lower arms
  { a:13, b:15, seg:'lowerArm' }, { a:14, b:16, seg:'lowerArm' },
  // Hands
  { a:15, b:17, seg:'wrist' },  { a:15, b:19, seg:'wrist' },
  { a:17, b:19, seg:'wrist' },  { a:16, b:18, seg:'wrist' },
  { a:16, b:20, seg:'wrist' },  { a:18, b:20, seg:'wrist' },
  // Legs
  { a:23, b:25, seg:'legs' },   { a:25, b:27, seg:'legs' },
  { a:24, b:26, seg:'legs' },   { a:26, b:28, seg:'legs' },
  // Feet
  { a:27, b:29, seg:'legs' },   { a:28, b:30, seg:'legs' },
  { a:27, b:31, seg:'legs' },   { a:28, b:32, seg:'legs' },
  { a:29, b:31, seg:'legs' },   { a:30, b:32, seg:'legs' },
];

const JOINT_SEG: Record<number, Seg> = {
  0:'neck',1:'neck',2:'neck',3:'neck',4:'neck',5:'neck',6:'neck',7:'neck',8:'neck',9:'neck',10:'neck',
  11:'trunk',12:'trunk',
  13:'upperArm',14:'upperArm',
  15:'lowerArm',16:'lowerArm',
  17:'wrist',18:'wrist',19:'wrist',20:'wrist',21:'wrist',22:'wrist',
  23:'trunk',24:'trunk',
  25:'legs',26:'legs',27:'legs',28:'legs',29:'legs',30:'legs',31:'legs',32:'legs',
};

// ─── Canvas draw — called every decoded frame ─────────────────────────────────
// NOTE: The video element is visible underneath the canvas (handles rotation correctly).
// The canvas is transparent — we only draw the skeleton overlay here.
// Landmark coordinates from MediaPipe are relative to the RAW video frame (videoWidth x videoHeight).
// The browser displays the video with CSS object-contain, which letterboxes it.
// We must compute the same letterbox rect to map landmarks to canvas pixels.
//
// ROTATION HANDLING: Some devices (phones, tablets) embed a 90° rotation tag in the
// video container. The browser auto-rotates the display so the video looks correct,
// but videoWidth/videoHeight still reflect the raw (unrotated) frame dimensions.
// We detect this by comparing the displayed aspect ratio to the raw aspect ratio:
//   - If they differ significantly AND the inverse matches, the video is rotated.
//   - In that case we swap effW/effH so the letterbox math uses the displayed geometry.

/**
 * Visibility tiers for landmark rendering:
 *   >= CONF_SOLID  : solid line + filled circle (high confidence)
 *   >= CONF_DASHED : dashed line + hollow circle at 40% opacity (estimated)
 *   <  CONF_DASHED : hidden
 */
const MIN_VISIBLE_LANDMARKS = 15;
const CONF_SOLID  = 0.50;
const CONF_DASHED = 0.15;

/**
 * letterboxRect — computes the letterbox rect for a video displayed with object-contain
 * inside a container of size (cW × cH). The video has raw dimensions (vW × vH).
 * Returns { x, y, w, h } in CSS pixels — the rect the video actually occupies.
 */
function letterboxRect(cW: number, cH: number, vW: number, vH: number) {
  const scale = Math.min(cW / vW, cH / vH);
  const drawW = vW * scale;
  const drawH = vH * scale;
  return { x: (cW - drawW) / 2, y: (cH - drawH) / 2, w: drawW, h: drawH };
}

/**
 * drawSkeleton — draws the skeleton on a canvas that covers the full container
 * (absolute inset-0). W/H are the container's CSS-pixel dimensions.
 * Landmark coordinates (0–1) are relative to the raw video frame; we must
 * apply the letterbox offset so they land on the visible video area.
 * Handles 90° rotation (phone videos) by swapping effW/effH when detected.
 */
function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  W: number, H: number,
  landmarks: any[],
  riskColors: boolean,
  segColors: SegColors | null,
  video?: HTMLVideoElement | null,
) {
  const CONF = CONF_DASHED; // minimum to draw anything
  const visibleCount = landmarks.filter(lm => lm && (lm.visibility ?? 1) >= CONF).length;
  if (visibleCount < MIN_VISIBLE_LANDMARKS) return;

  // Compute letterbox rect so landmarks map to the visible video area
  const rawW = video?.videoWidth  || W;
  const rawH = video?.videoHeight || H;
  // Rotation detection: if the browser auto-rotated the video, swap effective dims
  const effW=rawW,effH=rawH;
  const lb = letterboxRect(W, H, effW, effH);

  const px = (nx: number) => lb.x + nx * lb.w;
  const py = (ny: number) => lb.y + ny * lb.h;
  const lw = Math.min(2, Math.max(1.5, W / 400));
  const jr = Math.min(2.5, Math.max(2, W / 250));

  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  // Draw bones
  for (const conn of CONNECTIONS) {
    const la = landmarks[conn.a];
    const lb = landmarks[conn.b];
    if (!la || !lb) continue;
    const va = la.visibility ?? 1;
    const vb = lb.visibility ?? 1;
    if (va < CONF || vb < CONF) continue;
    const isDashed = va < CONF_SOLID || vb < CONF_SOLID;
    const color = (riskColors && segColors) ? segColors[conn.seg] : CYAN;
    ctx.globalAlpha = isDashed ? 0.4 : 1.0;
    ctx.lineWidth = lw;
    ctx.setLineDash(isDashed ? [4, 4] : []);
    ctx.beginPath();
    ctx.moveTo(px(la.x), py(la.y));
    ctx.lineTo(px(lb.x), py(lb.y));
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.globalAlpha = 1.0;

  // Draw joints
  for (let i = 0; i < landmarks.length; i++) {
    const pt = landmarks[i];
    if (!pt) continue;
    const v = pt.visibility ?? 1;
    if (v < CONF) continue;
    const seg = JOINT_SEG[i] ?? 'trunk';
    const color = (riskColors && segColors) ? segColors[seg] : CYAN;
    const x = px(pt.x), y = py(pt.y);
    if (v < CONF_SOLID) {
      // Hollow dashed circle — estimated position
      ctx.globalAlpha = 0.4;
      ctx.beginPath();
      ctx.arc(x, y, jr, 0, Math.PI * 2);
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      // Solid filled circle
      ctx.globalAlpha = 1.0;
      ctx.beginPath();
      ctx.arc(x, y, jr, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1.0;
}

// ─── Component ────────────────────────────────────────────────────────────────
export default function VideoUpload() {
  const [, navigate] = useLocation();
  const { sessions, taskProfile, setTaskProfile } = useSession();

  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [analysisState, setAnalysisState] = useState<AnalysisState>('idle');
  const [progress, setProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [resultId, setResultId] = useState<string | null>(null);
  const [liveScores, setLiveScores] = useState<{ rula: number; reba: number } | null>(null);
  const [riskColors, setRiskColors] = useState(true); // ON by default — risk colors are the primary value of the overlay
  const [framesAnalyzed, setFramesAnalyzed] = useState(0);

  const [assessor, setAssessor] = useState(()=>workspaceDefaults().assessor);
  const [department, setDepartment] = useState('');
  const [workLocation, setWorkLocation] = useState(()=>workspaceDefaults().location);
  const [notes, setNotes] = useState('');
  const [baselineId, setBaselineId] = useState('');
  const [configOpen, setConfigOpen] = useState(true);
  const [videoReady,setVideoReady]=useState(false);
  const [videoAspect, setVideoAspect] = useState<string>('16 / 9');
  const [motionProfileKey, setMotionProfileKey] = useState<MotionProfileKey>(() => inferMotionProfile(taskProfile.taskName));
  const motionProfileKeyRef = useRef<MotionProfileKey>(motionProfileKey);
  useEffect(() => { motionProfileKeyRef.current = motionProfileKey; }, [motionProfileKey]);
  // Capture protocol acknowledgement — resets when a new video is loaded
  const [protocolAcknowledged, setProtocolAcknowledged] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const poseLandmarkerRef = useRef<any>(null);
  const handLandmarkerRef = useRef<any>(null);
  const handAttemptedRef = useRef(false);
  const [handStatus,setHandStatus] = useState<'pending'|'ready'|'unavailable'>('pending');
  const [manualStatic,setManualStatic] = useState(false);
  const runIdRef = useRef(0);
  const mountedRef=useRef(true);
  const loadingRef=useRef(false);
  const frozenMotionRef=useRef<MotionProfileKey>(motionProfileKey);
  const taskProfileRef = useRef<TaskProfile>(taskProfile);
  const analysisTaskRef = useRef<TaskProfile>(taskProfile);

  // Refs for the overlay loop — no React state updates per frame
  const latestLandmarksRef = useRef<any[] | null>(null);
  const latestSegColorsRef = useRef<SegColors | null>(null);
  const snapshotsRef = useRef<ErgoSnapshot[]>([]);
  const calibrationRef=useRef(new SegmentCalibration());
  const diagnosticRef = useRef({ attempts: 0, detected: 0, lowVisibility: 0, rejected: 0, inferenceErrors: 0, lastInvalid: '', lastError: '' });
  const thumbnailDataUrlRef = useRef<string | undefined>(undefined);
  // Capture the peak RULA image during the exact sampled frame.
  const peakThumbScoreRef = useRef(-1);
  const lastSampleBucketRef = useRef(-1);

  const isRunningRef = useRef(false);
  const riskColorsRef = useRef(riskColors);
  useEffect(() => { riskColorsRef.current = riskColors; }, [riskColors]);

/**
 * sizeCanvas — sizes the canvas buffer to the container's CSS size × devicePixelRatio.
 * The canvas covers the full container (absolute inset-0), and drawSkeleton handles
 * the letterbox offset internally using video.videoWidth/videoHeight.
 * Returns { w, h, dpr } in CSS pixels, or null if the canvas hasn't laid out yet.
 */
  const sizeCanvasToVideoRect = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const w = canvas.offsetWidth;
    const h = canvas.offsetHeight;
    if (w < 4 || h < 4) return null;
    const dpr = window.devicePixelRatio || 1;
    const bufW = Math.round(w * dpr);
    const bufH = Math.round(h * dpr);
    if (canvas.width !== bufW || canvas.height !== bufH) {
      canvas.width  = bufW;
      canvas.height = bufH;
    }
    return { w, h, dpr };
  }, []);

  // Re-size canvas whenever the container changes size
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => sizeCanvasToVideoRect());
    ro.observe(canvas);
    sizeCanvasToVideoRect();
    return () => ro.disconnect();
  }, [sizeCanvasToVideoRect,videoUrl]);

  const handleFile = useCallback((file: File) => {
    if (analysisState === 'analyzing' || analysisState === 'loading-model') return;
    if (!file.type.startsWith('video/') && !/\.(mp4|mov|webm|avi|m4v|mkv)$/i.test(file.name)) {
      toast.error('Please upload a video file (mp4, mov, webm, avi).');
      return;
    }
    const url = URL.createObjectURL(file);
    setVideoReady(false);setVideoFile(file);
    setVideoUrl(url);
    setAnalysisState('idle');
    setProgress(0);
    setFramesAnalyzed(0);
    setResultId(null);
    setErrorMsg(null);
    setLiveScores(null);
    const resetSupport={...taskProfileRef.current,seatedSupport:false,cameraRollDeg:0,staticManualAngles:undefined,worksheet:undefined,rsiInputs:undefined,rnle:undefined}; taskProfileRef.current=resetSupport; setTaskProfile(resetSupport); setManualStatic(false);setBaselineId('');setNotes('');
    setProtocolAcknowledged(false); // require re-acknowledgement for each new video
  }, [videoUrl, setTaskProfile, analysisState]);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  }, [handleFile]);

  const handleInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value='';
  }, [handleFile]);

  const loadModel = useCallback(async () => {
    if (poseLandmarkerRef.current && handAttemptedRef.current) return;
    const { PoseLandmarker, HandLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_CDN);
    const base = { modelAssetPath: MODEL_URL };
    const opts = {
      runningMode: 'IMAGE' as const,
      numPoses: 1,
      minPoseDetectionConfidence: 0.3,
      minPosePresenceConfidence: 0.3,
      minTrackingConfidence: 0.3,
    };
    if (!poseLandmarkerRef.current) try {
      poseLandmarkerRef.current = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { ...base, delegate: 'GPU' as const }, ...opts,
      });
    } catch {
      poseLandmarkerRef.current = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: { ...base, delegate: 'CPU' as const }, ...opts,
      });
    }
    if (!handAttemptedRef.current) {
      handAttemptedRef.current=true;
      const options={runningMode:'IMAGE' as const,numHands:2,minHandDetectionConfidence:.5,minHandPresenceConfidence:.5};
      try {
        handLandmarkerRef.current=await HandLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath: HAND_MODEL_URL,delegate:'GPU'},...options});
      } catch {
        try { handLandmarkerRef.current=await HandLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath: HAND_MODEL_URL,delegate:'CPU'},...options}); }
        catch(error){console.warn('Dedicated hand model unavailable',error);}
      }
      setHandStatus(handLandmarkerRef.current?'ready':'unavailable');
    }
  }, []);

  const stopLoops = useCallback(() => {
    isRunningRef.current = false;
    runIdRef.current++;
  }, []);

  const sessionCtx = useContext(SessionContext);
  const addSession = useCallback((record: SessionRecord) => {
    sessionCtx?.addSession(record);
  }, [sessionCtx]);

  const finishAnalysis = useCallback(async () => {
    if (!isRunningRef.current) return;
    stopLoops();
    const snapshots = snapshotsRef.current;
    const video = videoRef.current;
    if (!video) return;
    video.pause();

    if (snapshots.length === 0) {
      const d = diagnosticRef.current;
      const counts = `Frames attempted: ${d.attempts}; poses detected: ${d.detected}; low visibility: ${d.lowVisibility}; rejected samples: ${d.rejected}; inference errors: ${d.inferenceErrors}.`;
      const explanation = d.detected > 0
        ? 'Pose detected, but no frame passed scoring validation.' + (d.lastInvalid ? ' Rejected angles: ' + d.lastInvalid + '.' : '')
        : d.inferenceErrors > 0 ? 'Pose inference failed. ' + d.lastError
          : d.attempts === 0 ? 'No decoded video frame reached pose inference.' : 'No pose detected in decoded frames.';
      setErrorMsg(explanation + ' ' + counts);
      setAnalysisState('error');
      return;
    }

    const record = summarizeSession(
      snapshots, analysisTaskRef.current, Math.round(Math.min(video.duration || 0, (lastSampleBucketRef.current + 1) / (analysisTaskRef.current.videoSampleRate??3))),
      'video-upload' as SessionSource,
      {
        assessor: assessor || undefined,
        department: department || undefined,
        location: workLocation || undefined,
        notes: notes || undefined,
        thumbnailDataUrl: thumbnailDataUrlRef.current,
        peakThumbnailVerified: !!thumbnailDataUrlRef.current,
        attemptedSamples: lastSampleBucketRef.current + 1,
        sampleRate:analysisTaskRef.current.videoSampleRate??3,
        exposureDurationSec:Math.min(video.duration,(lastSampleBucketRef.current+1)/(analysisTaskRef.current.videoSampleRate??3)),
        trackingDiagnostics: {...diagnosticRef.current},
        motionProfileKey: frozenMotionRef.current,
      },
    );
    if (baselineId) (record as any).baselineSessionId = baselineId;
    // Do NOT store blob URL — it dies on navigation.
    // Save the raw video blob to IndexedDB keyed by session ID instead.
    // SessionReport will call loadVideo(session.id) to get a fresh Object URL.
    (record as any).videoUrl = undefined;

    const d = diagnosticRef.current;
    if (record.trackingQuality === 'poor') toast.warning('Incomplete analysis', { description: `Accepted ${snapshots.length}/${lastSampleBucketRef.current + 1} scheduled samples. No pose: ${Math.max(0,d.attempts - d.detected - d.inferenceErrors)}; low visibility: ${d.lowVisibility}; rejected: ${d.rejected}; processing errors: ${d.inferenceErrors}. ${d.lastInvalid || d.lastError}`, duration: 12000 });
    // Commit the replay blob before exposing the saved assessment to deletion/navigation.
    if(videoFile){try{await saveVideo(record.id,videoFile);}catch(err){console.warn("[ErgoKit] Could not save replay",err);toast.warning("Video not saved",{description:"Assessment scores remain available, but replay storage failed."});}}
    addSession(record);
    if(!mountedRef.current)return;
    setResultId(record.id);
    setAnalysisState('done');
    setProgress(100);

    // Seek back to frame 0 and draw the first snapshot's skeleton as a "done" state
    if (video) {
      const drawFinalFrame = () => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const sized2 = sizeCanvasToVideoRect();
        if (!sized2) return;
        const { w: W, h: H, dpr } = sized2;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, W, H);
        // Find the snapshot closest to t=0 to show as the final overlay
        const firstSnap = snapshotsRef.current.slice().sort((a, b) => a.timestamp - b.timestamp)[0];
        const lm = firstSnap?.landmarks ?? latestLandmarksRef.current ?? [];
        const segColors = latestSegColorsRef.current;
        drawSkeleton(ctx, W, H, lm, true, segColors, videoRef.current);
      };
      video.currentTime = 0;
      const onSeeked = () => {
        video.removeEventListener('seeked', onSeeked);
        drawFinalFrame();
      };
      video.addEventListener('seeked', onSeeked);
      // Fallback: draw after 600ms regardless
      setTimeout(drawFinalFrame, 600);
    }

    toast.success('Analysis complete!', {
      description: `${snapshots.length} samples · Peak risk: ${riskLabel(record.peakRisk)}`,
      action: { label: 'View Report', onClick: () => navigate(`/sessions/${record.id}`) },
    });
  }, [stopLoops, assessor, department, workLocation, notes, baselineId, videoFile, addSession, navigate]);

  const analyzeFrames = useCallback(async (video: HTMLVideoElement, canvas: HTMLCanvasElement, runId: number) => {
    const ctx = canvas.getContext('2d');
    const rate=analysisTaskRef.current.videoSampleRate??3;
    const count = sampleCount(video.duration,rate);
    if (!ctx || !count) throw new Error('Video has no decodable duration or drawing context.');
    const active = () => isRunningRef.current && runIdRef.current === runId;
    for (let i = 0; i < count && active(); i++) {
      const time = sampleTime(i, video.duration,rate);
      lastSampleBucketRef.current = i;
      const d = diagnosticRef.current;
      d.attempts++;
      try {
        await seekDecodedFrame(video, time);
        if (!active()) return;
        // Separate inference per decoded frame: no wall-clock frame dropping,
        // no stale tracking state, and no blending across disjoint postures.
        const result = poseLandmarkerRef.current.detect(video);
        const raw = result?.landmarks?.[0];
        const worldRaw = result?.worldLandmarks?.[0];
        if (!raw?.length) continue;
        d.detected++;
        const visibility = [11,12,23,24,25,26].reduce((n,j) => n + (raw[j]?.visibility ?? 0), 0) / 6;
        if (visibility < 0.35) { d.lowVisibility++; continue; }
        // World landmarks are required for quantitative scoring. Do not treat
        // normalized image depth as metric 3-D data.
        if (!worldRaw?.length) { d.rejected++; d.lastInvalid = 'world landmarks unavailable'; continue; }
        const world = normalizeMediaPipeWorld(worldRaw,analysisTaskRef.current.cameraRollDeg??0);
        const skeletal=calibrationRef.current.observe(world,time*1000,raw);
        let hands:Partial<Record<Side,HandMeasurement>>={};
        if(handLandmarkerRef.current){
          try {
            const handResult=handLandmarkerRef.current.detect(video);
            hands=matchHands(handResult,raw,worldRaw,video.videoWidth,video.videoHeight);
          } catch(error){console.warn('Hand inference failed for sample',i,error);}
        }
        const snap = computeSnapshot(world, analysisTaskRef.current, MOTION_PROFILES[frozenMotionRef.current], true,{hands,image:raw,skeletal,manual:analysisTaskRef.current.staticManualAngles});
        const sized = sizeCanvasToVideoRect();
        if (sized) {
          ctx.setTransform(sized.dpr, 0, 0, sized.dpr, 0, 0);
          ctx.clearRect(0, 0, sized.w, sized.h);
          const colors = snap ? getSegmentColors(snap.angles) : null;
          drawSkeleton(ctx, sized.w, sized.h, raw, !!snap && riskColorsRef.current, colors, video);
        }
        if (!snap) {
          d.rejected++;
          const angles = extractAngles(world, true).angles;
          d.lastInvalid = validateAngles(angles).implausibleJoints.map(j => j + '=' + Number((angles as unknown as Record<string, number>)[j]).toFixed(1) + '°').join(', ') || 'insufficient visibility or invalid coordinates';
          continue;
        }
        latestLandmarksRef.current = raw;
        latestSegColorsRef.current = getSegmentColors(snap.angles);
        snapshotsRef.current.push({ ...snap, timestamp: time * 1000, landmarks: raw, sampleIndex: i });
        startTransition(() => { setFramesAnalyzed(n => n + 1); setLiveScores({ rula: snap.rula.score, reba: snap.reba.score }); });
        if (snap.rula.score > peakThumbScoreRef.current) {
          peakThumbScoreRef.current = snap.rula.score;
          thumbnailDataUrlRef.current = undefined;
          try {
            const thumb = document.createElement('canvas');
            thumb.width = video.videoWidth; thumb.height = video.videoHeight;
            const t = thumb.getContext('2d');
            if (t) {
              t.drawImage(video, 0, 0);
              drawSkeleton(t, thumb.width, thumb.height, raw, riskColorsRef.current, latestSegColorsRef.current);
              thumbnailDataUrlRef.current = thumb.toDataURL('image/jpeg', 0.93);
            }
          } catch { /* no verified thumbnail */ }
        }
      } catch (error) {
        d.inferenceErrors++;
        d.lastError = error instanceof Error ? error.message : String(error);
      } finally {
        if (active()) {
          setProgress(Math.round(100 * (i + 1) / count));
          await new Promise<void>(resolve => setTimeout(resolve, 0));
        }
      }
    }
  }, [sizeCanvasToVideoRect]);

  const analyzeVideo = useCallback(async () => {
    if (!videoFile || !videoUrl || !videoReady || loadingRef.current || isRunningRef.current) return;
    loadingRef.current=true;const runId=++runIdRef.current;frozenMotionRef.current=motionProfileKeyRef.current;
    analysisTaskRef.current={...taskProfileRef.current,staticManualAngles:manualStatic?{...taskProfileRef.current.staticManualAngles}:undefined,worksheet:taskProfileRef.current.worksheet?{...taskProfileRef.current.worksheet,staticPosture:manualStatic?taskProfileRef.current.worksheet.staticPosture:undefined}:undefined};
    setAnalysisState('loading-model');
    setErrorMsg(null);
    setLiveScores(null);
    setProgress(0);
    setFramesAnalyzed(0);
    snapshotsRef.current = [];
    calibrationRef.current.reset();
     diagnosticRef.current = { attempts: 0, detected: 0, lowVisibility: 0, rejected: 0, inferenceErrors: 0, lastInvalid: '', lastError: '' };
    peakThumbScoreRef.current = -1;
    lastSampleBucketRef.current = -1;
    thumbnailDataUrlRef.current = undefined;

    // Seek to frame 0 immediately so the video shows the first frame during model loading
    // (not a black screen from wherever the user left the scrubber)
    const videoEl = videoRef.current;
    if (videoEl) {
      videoEl.currentTime = 0;
      // Wait for seek to complete so the frame is visible during loading
      await new Promise<void>(resolve => {
        const onSeeked = () => { videoEl.removeEventListener('seeked', onSeeked); resolve(); };
        videoEl.addEventListener('seeked', onSeeked);
        // Fallback timeout in case seeked never fires (e.g. already at 0)
        setTimeout(resolve, 300);
      });
    }

    try { await loadModel(); } catch {
      loadingRef.current=false;if(!mountedRef.current||runId!==runIdRef.current)return;
      setErrorMsg('Failed to load the local full pose model. Check the browser console or use a complete offline build.');
      setAnalysisState('error');
      return;
    }

    loadingRef.current=false;
    if(!mountedRef.current||runId!==runIdRef.current){if(!mountedRef.current){poseLandmarkerRef.current?.close();handLandmarkerRef.current?.close();poseLandmarkerRef.current=null;handLandmarkerRef.current=null;}return;}
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas){setAnalysisState('error');setErrorMsg('Video unavailable. Select the source again.');return;}

    // Canvas sizing is handled by sizeCanvasToVideoRect() inside startOverlayLoop
    // on every frame — no need to pre-size here.

    latestLandmarksRef.current = null;
    latestSegColorsRef.current = null;
    resetAngleState(); // clear hold-last-valid state from any previous session
    isRunningRef.current = true;
    setAnalysisState('analyzing');

    video.pause();
    try {
      await analyzeFrames(video, canvas, runId);
      if (isRunningRef.current && runIdRef.current === runId) await finishAnalysis();
    } catch (error) {
      if (runIdRef.current !== runId) return;
      stopLoops();
      setErrorMsg(error instanceof Error ? error.message : String(error));
      setAnalysisState('error');
    }
  }, [videoFile, videoUrl, loadModel, analyzeFrames, finishAnalysis, stopLoops, manualStatic,videoReady]);

  const stopAnalysis = useCallback(() => {
    if(loadingRef.current){stopLoops();setAnalysisState('idle');return;}
    finishAnalysis();
  }, [finishAnalysis,stopLoops]);

  // Cleanup on unmount
  useEffect(() => {
    mountedRef.current=true;
    return () => { mountedRef.current=false;stopLoops();if(!loadingRef.current){poseLandmarkerRef.current?.close();handLandmarkerRef.current?.close();poseLandmarkerRef.current=null;handLandmarkerRef.current=null;} };
  }, [stopLoops]);

  useEffect(()=>()=>{if(videoUrl)URL.revokeObjectURL(videoUrl);},[videoUrl]);
  const isAnalyzing = analysisState === 'analyzing' || analysisState === 'loading-model';

  const updateProfile = (patch: Partial<TaskProfile>) => {
    if (isAnalyzing) return;
    const p = { ...taskProfileRef.current, ...patch };
    setTaskProfile(p);
    taskProfileRef.current = p;
  };

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-4">
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-lg bg-[oklch(0.25_0.04_240)] flex items-center justify-center">
          <Film className="w-5 h-5 text-sky-400" />
        </div>
        <div>
          <h1 className="text-xl font-bold text-foreground">Video Analysis</h1>
          <p className="text-sm text-muted-foreground">Upload a task video for automated ergonomic assessment</p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-5 gap-5">
        {/* Left: video (3/5) */}
        <div className="lg:col-span-3 space-y-3">
          {!videoFile ? (
            <div
              className={`border-2 border-dashed rounded-xl p-12 flex flex-col items-center justify-center gap-4 cursor-pointer transition-all min-h-[320px]
                ${isDragging ? 'border-sky-400 bg-sky-50' : 'border-border hover:border-sky-300 hover:bg-slate-50'}`}
              onDragOver={e => { e.preventDefault(); setIsDragging(true); }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => document.getElementById('video-input')?.click()}
            >
              <div className="w-16 h-16 rounded-full bg-slate-100 flex items-center justify-center">
                <Upload className="w-8 h-8 text-slate-400" />
              </div>
              <div className="text-center">
                <p className="font-semibold text-foreground">Drop your video here</p>
                <p className="text-sm text-muted-foreground mt-1">or click to browse · MP4, MOV, WebM, AVI</p>
              </div>
              <input id="video-input" type="file" accept="video/*" className="hidden" onChange={handleInputChange} />
            </div>
          ) : (
            <div className="space-y-3">
              {/* File bar */}
              <div className="flex items-center gap-3 p-3 bg-slate-50 rounded-lg border">
                <FileVideo className="w-5 h-5 text-sky-500 shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium truncate">{videoFile.name}</p>
                  <p className="text-xs text-muted-foreground">{(videoFile.size / 1024 / 1024).toFixed(1)} MB</p>
                </div>
                <Button variant="ghost" size="icon" className="shrink-0 h-7 w-7"
                  onClick={() => { stopLoops(); setVideoFile(null); setVideoUrl(null);setVideoReady(false); setAnalysisState('idle'); setLiveScores(null); }}
                  disabled={isAnalyzing}>
                  <X className="w-4 h-4" />
                </Button>
              </div>

              {/*
                VIDEO + CANVAS CONTAINER
                Video is ALWAYS visible (handles rotation correctly via browser CSS).
                Canvas is transparent overlay on top — only draws skeleton lines.
                During analysis: canvas visible (opacity 1), video controls hidden.
                Before/after: video visible with controls, canvas hidden (opacity 0).
              */}
              <div className="relative rounded-xl overflow-hidden bg-black w-full max-h-[70vh]" style={{ aspectRatio: videoAspect }}>
                <video
                  ref={videoRef}
                  src={videoUrl ?? undefined}
                  className="absolute inset-0 w-full h-full object-contain"
                  style={{ zIndex: 1, pointerEvents: isAnalyzing ? 'none' : 'auto' }}
                  controls={!isAnalyzing}
                  preload="auto"
                  playsInline
                  muted
                  onLoadedData={()=>setVideoReady(true)}
                  onError={()=>{stopLoops();setVideoReady(false);setAnalysisState('error');setErrorMsg('This video cannot be decoded by the browser. Use an MP4 (H.264) or WebM file.');}}
                  onLoadedMetadata={e => {
                    const v = e.currentTarget;
                    if (v.videoWidth && v.videoHeight) {
                      setVideoAspect(`${v.videoWidth} / ${v.videoHeight}`);
                    }
                  }}
                />
                <canvas
                  ref={canvasRef}
                  className="absolute inset-0 w-full h-full"
                  style={{
                    zIndex: 2,
                    pointerEvents: 'none',
                    opacity: isAnalyzing ? 1 : 0,
                    background: 'transparent',
                  }}
                />

                {/* HUD — only during analysis */}
                {isAnalyzing && (
                  <>
                    {/* Bottom bar */}
                    <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/80 to-transparent px-4 pt-6 pb-3 flex items-end gap-4" style={{ zIndex: 3 }}>
                      <div className="flex-1">
                        <div className="flex justify-between text-[11px] text-white/70 mb-1">
                          <span>{analysisState === 'loading-model' ? 'Loading model…' : `${framesAnalyzed} samples`}</span>
                          {liveScores && (
                            <span className="font-mono">
                              RULA <span className={liveScores.rula >= 5 ? 'text-red-400' : liveScores.rula >= 3 ? 'text-amber-400' : 'text-green-400'}>{liveScores.rula.toFixed(0)}</span>
                              {'  '}REBA <span className={liveScores.reba >= 8 ? 'text-red-400' : liveScores.reba >= 4 ? 'text-amber-400' : 'text-green-400'}>{liveScores.reba.toFixed(0)}</span>
                            </span>
                          )}
                        </div>
                        <Progress value={progress} className="h-0.5 bg-white/20" />
                      </div>
                      <Button size="sm"
                        className="h-7 px-3 bg-white/20 hover:bg-white/30 text-white border border-white/30 gap-1.5 text-xs shrink-0 font-semibold"
                        onClick={stopAnalysis}>
                        <StopCircle className="w-3.5 h-3.5" /> {analysisState==='loading-model'?'Cancel loading':'Stop & finish'}
                      </Button>
                    </div>

                    {/* Risk color toggle — top right */}
                    <button
                      className={`absolute top-2 right-2 flex items-center gap-1.5 px-2.5 py-1.5 rounded-full text-[11px] font-semibold transition-all shadow-md ${
                        riskColors
                          ? 'bg-white/90 text-slate-800 border border-white/60'
                          : 'bg-black/60 text-white/70 border border-white/20 hover:bg-black/80'
                      }`}
                      style={{ zIndex: 3 }}
                      onClick={() => setRiskColors(v => !v)}
                      title={riskColors ? 'Click to show plain skeleton' : 'Click to show risk colors'}
                    >
                      <span className={`w-2 h-2 rounded-full ${riskColors ? 'bg-green-500' : 'bg-slate-400'}`} />
                      {riskColors ? 'Risk Colors' : 'Plain'}
                    </button>
                  </>
                )}
              </div>

              {/* Result / error banners */}
              {analysisState === 'done' && resultId && (
                <div className="flex items-center gap-3 p-4 bg-green-50 border border-green-200 rounded-lg">
                  <CheckCircle2 className="w-5 h-5 text-green-600 shrink-0" />
                  <div className="flex-1">
                    <p className="text-sm font-semibold text-green-800">Analysis complete</p>
                    <p className="text-xs text-green-700">{framesAnalyzed} samples collected</p>
                  </div>
                  <Button size="sm" className="bg-green-600 hover:bg-green-700 text-white gap-1"
                    onClick={() => navigate(`/sessions/${resultId}`)}>
                    View Report <ChevronRight className="w-3 h-3" />
                  </Button>
                </div>
              )}
              {analysisState === 'error' && (
                <div className="flex items-start gap-3 p-4 bg-red-50 border border-red-200 rounded-lg">
                  <AlertCircle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
                  <div>
                    <p className="text-sm font-semibold text-red-800">Analysis failed</p>
                    <p className="text-xs text-red-700 mt-0.5">{errorMsg}</p>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: controls (2/5) */}
        <div className="lg:col-span-2 space-y-3">
          {/* Capture protocol warning — shown when a video is loaded but not yet acknowledged */}
          {videoFile && !protocolAcknowledged && !isAnalyzing && analysisState === 'idle' && (
            <div className="rounded-xl border border-amber-300 bg-amber-50 p-4 space-y-3">
              <div className="flex items-center gap-2">
                <ShieldAlert className="w-5 h-5 text-amber-600 flex-shrink-0" />
                <p className="text-sm font-semibold text-amber-900">Capture Protocol Check</p>
              </div>
              <p className="text-xs text-amber-800 leading-relaxed">
                For accurate ergonomic scoring, confirm your recording meets all four requirements:
              </p>
              <ul className="space-y-2">
                <li className="flex items-start gap-2 text-xs text-amber-800">
                  <User className="w-3.5 h-3.5 mt-0.5 text-amber-600 flex-shrink-0" />
                  <span><strong>Full body visible</strong> — head, torso, arms, and legs must all be in frame throughout the task</span>
                </li>
                <li className="flex items-start gap-2 text-xs text-amber-800">
                  <Eye className="w-3.5 h-3.5 mt-0.5 text-amber-600 flex-shrink-0" />
                  <span><strong>Side profile angle</strong> — camera positioned at 90° to the worker’s sagittal plane for accurate trunk and limb angles</span>
                </li>
                <li className="flex items-start gap-2 text-xs text-amber-800">
                  <Ruler className="w-3.5 h-3.5 mt-0.5 text-amber-600 flex-shrink-0" />
                  <span><strong>6–8 feet minimum distance</strong> — worker should occupy at least 40% of frame height; closer clips cause keypoint dropout</span>
                </li>
                <li className="flex items-start gap-2 text-xs text-amber-800">
                  <Film className="w-3.5 h-3.5 mt-0.5 text-amber-600 flex-shrink-0" />
                  <span><strong>Good lighting, no motion blur</strong> — well-lit scene without heavy shadows; fast throws or swings may reduce tracking confidence</span>
                </li>
              </ul>
              <Button
                size="sm"
                className="w-full bg-amber-600 hover:bg-amber-700 text-white text-xs h-8"
                onClick={() => setProtocolAcknowledged(true)}
              >
                <CheckCircle2 className="w-3.5 h-3.5 mr-1.5" />
                Video meets these requirements — proceed
              </Button>
            </div>
          )}
          <Button
            className="w-full gap-2 bg-sky-600 hover:bg-sky-700 text-white h-12 text-base font-semibold shadow-md disabled:opacity-40"
            disabled={!videoFile || !videoReady || isAnalyzing || !protocolAcknowledged}
            onClick={analyzeVideo}
          >
            {isAnalyzing ? (
              <>
                <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                {analysisState === 'loading-model' ? 'Loading model…' : `Analyzing… ${progress}%`}
              </>
            ) : (
              <>
                <Play className="w-5 h-5" />
                {videoFile ? 'Analyze Video' : 'Upload a video to begin'}
              </>
            )}
          </Button>

          <Card>
            <CardHeader className="pb-2 cursor-pointer select-none" onClick={() => setConfigOpen(o => !o)}>
              <CardTitle className="text-sm flex items-center justify-between">
                <span className="flex items-center gap-2">
                  <Settings2 className="w-4 h-4 text-sky-500" />
                  Task Configuration
                </span>
                {configOpen ? <ChevronUp className="w-4 h-4 text-muted-foreground" /> : <ChevronDown className="w-4 h-4 text-muted-foreground" />}
              </CardTitle>
            </CardHeader>
            {configOpen && (
              <CardContent className="space-y-4 pt-0">
              <fieldset disabled={isAnalyzing} className="space-y-4">
                <div className="space-y-1.5">
                  <Label className="text-xs">Task Name</Label>
                  <Input value={taskProfile.taskName} onChange={e => updateProfile({ taskName: e.target.value })}
                    placeholder="e.g. Assembly Line Station 3" className="h-8 text-sm" />
                </div>
                <div className="space-y-1.5">
                  <Label className="text-xs">Load Weight: <span className="font-semibold">{taskProfile.loadWeight} kg</span></Label>
                  <Slider value={[taskProfile.loadWeight]} onValueChange={([v]) => updateProfile({ loadWeight: v })}
                    min={0} max={50} step={0.5} className="py-1" />
                </div>
                <div className="space-y-1.5">
                  <Label className="text-xs">Repetitions/min: <span className="font-semibold">{taskProfile.repRate}</span></Label>
                  <Slider value={[taskProfile.repRate]} onValueChange={([v]) => updateProfile({ repRate: v })}
                    min={0} max={60} step={1} className="py-1" />
                </div>
                <div className="space-y-1.5">
                  <label className="flex items-center gap-2 text-xs mb-3"><input type="checkbox" checked={taskProfile.seatedSupport === true} onChange={e => updateProfile({seatedSupport:e.target.checked})} disabled={isAnalyzing} /> Seated with feet supported (confirm for this task)</label>
                   <Label className="text-xs">Motion Profile</Label>
                  <Select disabled={isAnalyzing} value={motionProfileKey} onValueChange={v => {
                    const k = v as MotionProfileKey;
                    setMotionProfileKey(k);
                    motionProfileKeyRef.current = k;
                  }}>
                    <SelectTrigger className="h-8 text-xs"><SelectValue /></SelectTrigger>
                    <SelectContent>
                      {(Object.values(MOTION_PROFILES)).map(p => (
                        <SelectItem key={p.key} value={p.key}>
                          <span className="font-medium">{p.label}</span>
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                  <p className="text-[10px] text-muted-foreground">{MOTION_PROFILES[motionProfileKey].description}</p>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="space-y-1.5">
                    <Label className="text-xs">Duration</Label>
                    <Select disabled={isAnalyzing} value={taskProfile.duration} onValueChange={v => updateProfile({ duration: v as TaskProfile['duration'] })}>
                      <SelectTrigger className="h-8 text-xs"><SelectValue /></SelectTrigger>
                      <SelectContent>
                        <SelectItem value="short">Short (&lt;1 hr)</SelectItem>
                        <SelectItem value="moderate">Moderate (1–2 hr)</SelectItem>
                        <SelectItem value="long">Long (&gt;2 hr)</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-1.5">
                    <Label className="text-xs">Coupling</Label>
                    <Select disabled={isAnalyzing} value={taskProfile.coupling} onValueChange={v => updateProfile({ coupling: v as TaskProfile['coupling'] })}>
                      <SelectTrigger className="h-8 text-xs"><SelectValue /></SelectTrigger>
                      <SelectContent>
                        <SelectItem value="good">Good</SelectItem>
                        <SelectItem value="fair">Fair</SelectItem>
                        <SelectItem value="poor">Poor</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>
                <p className="text-xs text-muted-foreground">Hand model: {handStatus==='ready'?'loaded locally':handStatus==='unavailable'?'unavailable — wrist review required':'loads when analysis starts'}. Pose coverage does not guarantee reliable wrist or head angles.</p>
                <details className="border rounded-md p-2 text-xs"><summary className="cursor-pointer font-medium">Optional manual angle overrides — static clips only</summary><label className="flex gap-2 items-center mt-2"><input type="checkbox" checked={manualStatic} onChange={e=>{setManualStatic(e.target.checked);if(!e.target.checked)updateProfile({staticManualAngles:undefined});}} /> I confirm this is a single unchanging posture; entered values apply to every sampled frame.</label>{manualStatic&&<div className="grid grid-cols-2 gap-2 mt-2">{([['leftWrist','L wrist bend'],['rightWrist','R wrist bend'],['neckRelativeSigned','Neck (+flex/-ext)'],['leftLowerArm','L elbow flexion'],['rightLowerArm','R elbow flexion'],['leftUpperArm','L upper arm (+flex/-ext)'],['rightUpperArm','R upper arm (+flex/-ext)']] as [keyof ManualAngles,string][]).map(([key,label])=><label key={key}>{label}<Input type="number" step="0.1" value={taskProfile.staticManualAngles?.[key]??''} placeholder="Auto" onChange={e=>{const next={...taskProfileRef.current.staticManualAngles};const n=Number(e.target.value);if(e.target.value==='')delete next[key];else if(validManual(key,n))next[key]=n;else return;updateProfile({staticManualAngles:next});}} /></label>)}</div>}<p className="mt-2 text-muted-foreground">Blank means automatic. Use independently measured angles only. Overrides do not confirm wrist deviation, twist, support or exposure.</p></details>
                <details className="border rounded-md p-2 text-xs" open><summary className="font-medium cursor-pointer">Analysis quality</summary><div className="grid grid-cols-2 gap-2 mt-2"><label>Sampling frequency<select className="w-full border rounded p-1 mt-1" value={taskProfile.videoSampleRate??3} onChange={e=>updateProfile({videoSampleRate:Number(e.target.value) as 3|6|10})}><option value={3}>3 Hz · Standard</option><option value={6}>6 Hz · Moving tasks</option><option value={10}>10 Hz · Fast tasks</option></select></label><label>Measured camera roll (°)<Input type="number" min={-45} max={45} step="0.1" value={taskProfile.cameraRollDeg??0} onChange={e=>updateProfile({cameraRollDeg:Math.max(-45,Math.min(45,Number(e.target.value)||0))})}/></label></div><p className="text-muted-foreground mt-2">Use a level camera; positive roll means a true vertical line leans right at the top. Higher sampling takes more processing and storage. Brief movements can still be missed.</p></details>
                <RnleInputs profile={taskProfile} onChange={updateProfile}/>
                <WorksheetInputs profile={taskProfile} onChange={updateProfile} allowStatic={manualStatic}/>
              </fieldset>
              </CardContent>
            )}
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-sm">Assessment Details</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3 pt-0"><fieldset disabled={isAnalyzing} className="space-y-3">
              <div className="space-y-1.5">
                <Label className="text-xs">Assessor Name</Label>
                <Input value={assessor} onChange={e => setAssessor(e.target.value)} placeholder="Optional" className="h-8 text-sm" />
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs">Department / Area</Label>
                <Input value={department} onChange={e => setDepartment(e.target.value)} placeholder="e.g. Assembly, Warehouse" className="h-8 text-sm" />
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs">Location / Station</Label>
                <Input value={workLocation} onChange={e => setWorkLocation(e.target.value)} placeholder="e.g. Line 3, Bay 7" className="h-8 text-sm" />
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs">Reassessment of</Label>
                <Select disabled={isAnalyzing} value={baselineId || 'none'} onValueChange={v => setBaselineId(v === 'none' ? '' : v)}>
                  <SelectTrigger className="h-8 text-xs"><SelectValue placeholder="None (new assessment)" /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="none">None (new assessment)</SelectItem>
                    {sessions.map(s => (
                      <SelectItem key={s.id} value={s.id}>{s.id} — {s.taskName}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-1.5">
                <Label className="text-xs">Notes</Label>
                <Input value={notes} onChange={e => setNotes(e.target.value)} placeholder="Optional reviewer notes" className="h-8 text-sm" />
              </div></fieldset>
            </CardContent>
          </Card>

          <div className="text-xs text-muted-foreground bg-slate-50 rounded-lg p-3 border space-y-1">
            <p className="font-semibold text-foreground">Tips for best results</p>
            <p>• Worker should fill at least 30% of the frame</p>
            <p>• Good lighting, avoid strong backlighting</p>
            <p>• Side or 45° angle works best; avoid directly behind</p>
            <p>• Full body visible (head to feet) gives most accurate scores</p>
          </div>
        </div>
      </div>
    </div>
  );
}

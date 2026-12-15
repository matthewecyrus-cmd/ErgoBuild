import {describe,it,expect} from 'vitest';
import {SegmentCalibration,EDGES,projectStableLimbs,fitObservedLimbs,skeletalReviewReason,QUALITY_CONFIG} from '../skeletal-calibration';
import {computeSnapshot,DEFAULT_TASK_PROFILE,summarizeSession} from '../ergo-engine';
import {geometryCapture,hasMeasuredRnle,hasRevisedRsi,skeletalSummaryText} from '../report-evidence';
import {measureSegments} from '../segment-kinematics';
function neutral(){
 const p=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:1}));
 for(let s=0;s<2;s++){
 const x=s===0?-.18:.18;
 for(const [i,y,z] of [[11,1.5,0],[13,1.2,0],[15,.95,0],[17,.88,0],[19,.88,0],[21,.9,0],[23,1,0],[25,.55,0],[27,.1,0],[29,.05,-.03],[31,.05,.15]])p[i+s]={x,y,z,visibility:1};
 p[7+s]={x:x/2,y:1.69,z:0,visibility:1};
 }
 for(const [i,x,y,z] of [[0,0,1.7,.09],[2,-.04,1.74,.07],[5,.04,1.74,.07],[9,-.03,1.65,.07],[10,.03,1.65,.07]])p[i]={x,y,z,visibility:1};
 return p;
}
type P=ReturnType<typeof neutral>;
const ready=(p=neutral())=>{const c=new SegmentCalibration();for(let i=0;i<9;i++)c.observe(p,i*250);return c;};
function extend(p:P,a:number,b:number,f:number){p[b]={...p[b],x:p[a].x+(p[b].x-p[a].x)*f,y:p[a].y+(p[b].y-p[a].y)*f,z:p[a].z+(p[b].z-p[a].z)*f};return p;}
describe('subject-local segment reference',()=>{
 it('requires independent time-spaced samples and does not declare the warmup reliable',()=>{
  const c=new SegmentCalibration(),p=neutral();
  for(let i=0;i<100;i++)expect(c.observe(p,i).phase).toBe('collecting');
  const q=c.observe(p,250);expect(q.edges.leftUpper.status).toBe('collecting');
  for(let i=2;i<9;i++)c.observe(p,i*250);
  const r=c.observe(p,2250);expect(r.phase).toBe('ready');expect(r.flagged).toEqual([]);expect(r.references.leftUpper?.samples).toBe(9);
 });
 it('retains natural bilateral differences without averaging sides',()=>{
  const p=neutral();extend(p,12,14,1.2);extend(p,14,16,.9);
  const q=ready(p).observe(p,2500);
  expect(q.references.leftUpper?.meters).toBeCloseTo(.3);expect(q.references.rightUpper?.meters).toBeCloseTo(.36);
 });
 it('robust reference tolerates one outlier and freezes instead of adapting to later anomalies',()=>{
  const c=new SegmentCalibration(),p=neutral();
  for(let i=0;i<9;i++)c.observe(i===3?extend(neutral(),11,13,1.6):p,i*250);
  const q=c.observe(extend(neutral(),11,13,1.6),2500);
  expect(q.references.leftUpper?.meters).toBeCloseTo(.3);
  expect(q.edges.leftUpper.status).toBe('severe');
  expect(q.severe).toContain('leftUpper');
  for(let i=0;i<30;i++)c.observe(extend(neutral(),11,13,1.6),2750+i*250);
  expect(c.observe(p,11000).references.leftUpper?.meters).toBeCloseTo(.3);
 });
 it('unstable references remain unavailable after bounded calibration window',()=>{
  const c=new SegmentCalibration();
  for(let i=0;i<24;i++)c.observe(extend(neutral(),11,13,i%2?1.6:.65),i*250);
  const q=c.observe(neutral(),11000);
  expect(q.phase).toBe('partial');expect(q.edges.leftUpper.status).toBe('unstable');expect(q.references.leftUpper).toBeUndefined();
 });
 it('requires high visibility in both image and metric landmarks',()=>{
  const c=new SegmentCalibration(),p=neutral(),image=neutral();image[13].visibility=.6;
  for(let i=0;i<9;i++)c.observe(p,i*250,image);
  const q=c.observe(p,11000,image);
  expect(q.edges.leftUpper.status).toBe('unavailable');expect(q.edges.leftForearm.status).toBe('unavailable');
  expect(q.references.leftUpper).toBeUndefined();expect(q.references.rightUpper).toBeDefined();
 });
 it('resets when explicitly requested or time reverses',()=>{
  const c=ready();expect(c.observe(neutral(),0).phase).toBe('collecting');
  c.reset();const p=extend(neutral(),11,13,1.3);
  for(let i=0;i<9;i++)c.observe(p,i*250);
  expect(c.observe(p,2500).references.leftUpper?.meters).toBeCloseTo(.39);
 });
 it('is invariant to rigid motion, including rapid direction changes',()=>{
  const p=neutral(),c=ready(p);
  const q=p.map(v=>({...v,x:v.z+2,z:-v.x-1,y:v.y+1}));
  expect(c.observe(q,2500).flagged).toEqual([]);
  const r=neutral();const shoulder=r[11];r[13]={...r[13],y:shoulder.y,z:.3};r[15]={...r[15],y:shoulder.y+.25,z:.3};
  const a=c.observe(r,2750);expect(a.edges.leftUpper.status).toBe('consistent');expect(a.edges.leftForearm.status).toBe('consistent');
  expect(measureSegments(r).leftUpper?.degrees).toBeCloseTo(90);
 });
 it('marks affected joints only and preserves manual overrides',()=>{
  const c=ready(),p=extend(neutral(),11,13,1.45),q=c.observe(p,2500);
  expect(skeletalReviewReason(q,'leftUpperArm')).toContain('leftUpper severe');
  expect(skeletalReviewReason(q,'rightUpperArm')).toBeUndefined();
  const snap=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p,skeletal:q,manual:{leftUpperArm:30}})!;
  expect(snap).not.toBeNull();expect(snap.jointEvidence?.leftUpperArm.source).toBe('manual');expect(snap.jointEvidence?.leftLowerArm.review).toBe(true);
  expect(snap.skeletalQuality?.severe).toContain('leftUpper');
 });
});
describe('bounded diagnostic reconstruction',()=>{
 it('restores reference lengths while preserving angles and original input',()=>{
  const c=ready(),p=neutral();
  extend(p,11,13,1.08);extend(p,13,15,.95);
  const raw=JSON.stringify(p),q=c.observe(p,2500),r=projectStableLimbs(p,q);
  expect(r.applied).toContain('leftUpper');expect(r.applied).toContain('leftForearm');
  expect(r.maximumDisplacement).toBeLessThanOrEqual(QUALITY_CONFIG.maxDisplacement);
  expect(Math.hypot(r.points[13].x-r.points[11].x,r.points[13].y-r.points[11].y,r.points[13].z-r.points[11].z)).toBeCloseTo(.3);
  expect(measureSegments(r.points).leftElbow?.degrees).toBeCloseTo(measureSegments(p).leftElbow!.degrees);
  expect(JSON.stringify(p)).toBe(raw);
 });
 it('never projects a chain with a severe length deviation or an occluded point',()=>{
  const c=ready(),p=extend(neutral(),11,13,1.5);p[16].visibility=.2;
  const r=projectStableLimbs(p,c.observe(p,2500));
  expect(r.applied).not.toContain('leftUpper');expect(r.applied).not.toContain('rightForearm');
  expect(r.points[13]).toEqual(p[13]);expect(r.points[16]).toEqual(p[16]);
 });
 it('two-link inverse kinematics corrects a noisy elbow in exact synthetic geometry',()=>{
  const c=ready(),p=neutral(),root=p[11];
  // True upper arm 0.30 m down and true forearm 0.25 m forward.
  p[13]={...p[13],y:root.y-.30,z:.04}; // noisy elbow only
  p[15]={...p[15],y:root.y-.30,z:.25};
  const q=c.observe(p,2500),r=fitObservedLimbs(p,q);
  expect(r.applied).toContain('leftUpper');
  expect(r.points[11]).toEqual(p[11]);expect(r.points[15]).toEqual(p[15]);
  expect(measureSegments(r.points).leftElbow?.degrees).toBeCloseTo(90,5);
  expect(Math.abs(measureSegments(r.points).leftElbow!.degrees-90)).toBeLessThan(Math.abs(measureSegments(p).leftElbow!.degrees-90));
  expect(r.maximumDisplacement).toBeLessThanOrEqual(.06);
 });
 it('inverse kinematics refuses impossible endpoint distances and missing landmarks',()=>{
  const c=ready(),p=neutral();p[15].y=.89;p[16].visibility=.2;
  const r=fitObservedLimbs(p,c.observe(p,2500));
  expect(r.applied).not.toContain('leftUpper');expect(r.applied).not.toContain('rightUpper');
 });
 it('retains raw candidate scores and exports diagnostic provenance separately',()=>{
  const c=ready(),p=extend(neutral(),11,13,1.08),q=c.observe(p,2500);
  const raw=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p})!;
  const calibrated=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p,skeletal:q})!;
  expect(calibrated.rula.score).toBe(raw.rula.score);expect(calibrated.reba.score).toBe(raw.reba.score);
  expect(calibrated.angles.leftUpperArm).toBe(raw.angles.leftUpperArm);
  const record=summarizeSession([calibrated],DEFAULT_TASK_PROFILE,1,'video-upload',{attemptedSamples:1});
  expect(record.analysisVersion).toBe('field-qa-v8');expect(record.skeletalSummary?.ready).toBe(1);
  expect(skeletalSummaryText(record)).toContain('Consistency is not measurement accuracy');
  expect(geometryCapture(record).frames[0].skeletalQuality?.projection?.applied).toContain('leftUpper');
 });
});

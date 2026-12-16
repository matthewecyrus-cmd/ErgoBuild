import {describe,it,expect} from 'vitest';
import {measureSegments,type V} from '../segment-kinematics';
import {computeSnapshot,DEFAULT_TASK_PROFILE,summarizeSession,normalizeMediaPipeWorld} from '../ergo-engine';
import {geometryCapture} from '../report-evidence';
import {observedCandidate} from '../worksheet-adapter';
const rad=(d:number)=>d*Math.PI/180;
const rotX=(p:V,a:number):V=>({x:p.x,y:p.y*Math.cos(rad(a))-p.z*Math.sin(rad(a)),z:p.y*Math.sin(rad(a))+p.z*Math.cos(rad(a))});
const rotY=(p:V,a:number):V=>({x:p.x*Math.cos(rad(a))+p.z*Math.sin(rad(a)),y:p.y,z:-p.x*Math.sin(rad(a))+p.z*Math.cos(rad(a))});
const rotZ=(p:V,a:number):V=>({x:p.x*Math.cos(rad(a))-p.y*Math.sin(rad(a)),y:p.x*Math.sin(rad(a))+p.y*Math.cos(rad(a)),z:p.z});
const add=(a:V,b:V):V=>({x:a.x+b.x,y:a.y+b.y,z:a.z+b.z});
const sub=(a:V,b:V):V=>({x:a.x-b.x,y:a.y-b.y,z:a.z-b.z});
const around=(p:V,c:V,fn:(p:V)=>V)=>add(c,fn(sub(p,c)));
function stand(){
 const p=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:1}));
 for(let s=0;s<2;s++){
  const x=s===0?-.18:.18;
  for(const [i,y,z] of [[11,1.5,0],[13,1.2,0],[15,.95,0],[17,.88,0],[19,.88,0],[21,.9,0],[23,1,0],[25,.55,0],[27,.1,0],[29,.05,-.03],[31,.05,.15]])p[i+s]={x,y,z,visibility:1};
  p[7+s]={x:x/2,y:1.69,z:0,visibility:1};
 }
 for(const [i,x,y,z] of [[0,0,1.7,.09],[2,-.04,1.74,.07],[5,.04,1.74,.07],[9,-.03,1.65,.07],[10,.03,1.65,.07]])p[i]={x,y,z,visibility:1};
 return p;
}
type P=ReturnType<typeof stand>;
const change=(p:P,ids:number[],center:V,fn:(p:V)=>V)=>{for(const i of ids)p[i]={...p[i],...around(p[i],center,fn)};return p;};
const upper=[0,2,5,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22];
const face=[0,2,5,7,8,9,10];
function pose(pitch=0,left=0,right=0,head=0,twist=0){
 const p=stand(),hip={x:0,y:1,z:0},shoulder={x:0,y:1.5,z:0};
 change(p,[13,15,17,19,21],p[11],v=>rotX(v,-left));
 change(p,[14,16,18,20,22],p[12],v=>rotX(v,-right));
 change(p,face,{x:0,y:1.69,z:0},v=>rotX(v,head));
 change(p,upper,shoulder,v=>rotY(v,twist));
 change(p,upper,hip,v=>rotX(v,pitch));
 return p;
}
const expectAngle=(n:number|undefined,d:number)=>expect(n).toBeCloseTo(d,5);
describe('Synthetic local segment benchmark — exact reference geometry',()=>{
 it.each([-35,-20,0,10,35,60,85])('signed trunk inclination %s',d=>{
  const a=measureSegments(pose(d));expectAngle(a.trunkPitch?.degrees,d);expectAngle(a.trunkSide?.degrees,0);expectAngle(a.trunkTwist?.degrees,0);
 });
 it.each([-40,-20,0,20,45,90,135,160])('signed arm flexion / extension %s',d=>{
  const a=measureSegments(pose(30,d,12));expectAngle(a.leftUpper?.degrees,d);expectAngle(a.rightUpper?.degrees,12);
 });
 it.each([-35,0,35])('signed head pitch %s independent of trunk flexion',d=>{
  const a=measureSegments(pose(25,0,0,d));expectAngle(a.headPitch?.degrees,d);expectAngle(a.headPitchVertical?.degrees,25+d);
 });
 it.each([-45,-30,0,30,45])('isolates true axial twist %s from 40-degree flexion',d=>{
  const a=measureSegments(pose(40,20,0,0,d));expectAngle(a.trunkTwist?.degrees,d);expectAngle(a.trunkPitch?.degrees,40);
 });
 it.each([-35,-20,20,35])('isolates lateral bend %s from twist',d=>{
  const p=change(stand(),upper,{x:0,y:1,z:0},v=>rotZ(v,-d));
  const a=measureSegments(p);expectAngle(a.trunkSide?.degrees,d);expectAngle(a.trunkTwist?.degrees,0);expectAngle(a.trunkPitch?.degrees,0);
 });
 it('pure coronal shoulder abduction is not a false zero sagittal reading',()=>{
  const p=change(stand(),[13,15,17,19,21],stand()[11],v=>rotZ(v,-90));
  const a=measureSegments(p);expectAngle(a.leftAbduction?.degrees,90);expectAngle(a.leftElevation?.degrees,90);expect(a.leftUpper).toBeUndefined();
  const snap=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p})!;
  expect(snap.angles.leftUpperArm).toBeCloseTo(90);expect(snap.jointEvidence?.leftUpperArm.review).toBe(true);
 });
 it.each([0,30,60,90,120,180,270,359])('invariant under whole-body camera yaw %s and translation',d=>{
  const p=pose(35,-30,105,-20,25);
  const q=p.map(v=>({...v,...add(rotY(v,d),{x:2,y:-3,z:5})}));
  const a=measureSegments(p),b=measureSegments(q);
  for(const k of ['trunkPitch','trunkSide','trunkTwist','leftUpper','rightUpper','headPitch','headTwist','leftElbow','rightKnee'] as const)expectAngle(b[k]?.degrees,a[k]!.degrees);
 });
 it('compensates camera roll when a measured up vector is supplied',()=>{
  const p=pose(30,50,0,-15,20);
  const a=measureSegments(p),q=p.map(v=>({...v,...rotZ(v,25)}));
  const b=measureSegments(q,rotZ({x:0,y:1,z:0},25));
  expectAngle(b.trunkPitch?.degrees,a.trunkPitch!.degrees);expectAngle(b.leftUpper?.degrees,a.leftUpper!.degrees);expectAngle(b.trunkTwist?.degrees,a.trunkTwist!.degrees);
 });
 it('elbow and knee bend use zero-straight convention',()=>{
  const p=stand();change(p,[15,17,19,21],p[13],v=>rotX(v,-90));change(p,[27,29,31],p[25],v=>rotX(v,75));
  const a=measureSegments(p);expectAngle(a.leftElbow?.degrees,90);expectAngle(a.leftKnee?.degrees,75);expectAngle(a.rightKnee?.degrees,0);
 });
 it('degenerate and occluded frames return unavailable, not zero angles',()=>{
  const p=stand();p[24]={...p[23]};p[15]={...p[13]};
  const a=measureSegments(p);expect(a.trunkPitch).toBeUndefined();expect(a.leftElbow).toBeUndefined();expectAngle(a.leftKnee?.degrees,0);
  const q=stand();q[2].visibility=.1;q[13].visibility=.2;
  const b=measureSegments(q);expect(b.headPitch).toBeUndefined();expect(b.leftUpper).toBeUndefined();expect(b.leftElbow).toBeUndefined();
  q[13].visibility=.5;expect(measureSegments(q).leftUpper?.review).toBe(true);
 });
 it('head turn does not flip body flexion sign',()=>{
  const p=pose(30,-25,0);change(p,face,{x:0,y:1.69,z:0},v=>rotY(v,150));
  const a=measureSegments(p);expectAngle(a.trunkPitch?.degrees,30);expectAngle(a.leftUpper?.degrees,-25);
 });
 it('active normalized world pipeline preserves signed values for scoring and audit',()=>{
  const p=pose(-25,-30,110,-10);
  const world=normalizeMediaPipeWorld(p.map(v=>({...v,y:-v.y})));
  const snap=computeSnapshot(world,DEFAULT_TASK_PROFILE,undefined,true,{image:p})!;
  expect(snap).not.toBeNull();
  // Scoring uses original segment evidence until a correction passes held-out validation.
  expectAngle(snap.angles._p2s?.trunkPitchSigned, -25);
  expectAngle(snap.angles._p2s?.leftUpperSigned, -30);
  expect(snap.angles.trunkFlexion).toBeCloseTo(25);
  const q=snap.angles._p2s!;
  expect(observedCandidate({...q,upperSigned:q.leftUpperSigned},DEFAULT_TASK_PROFILE,'left').upper).toBeCloseTo(-30);
  // Audit path (segmentAngles) preserves raw uncalibrated geometric evidence
  expect(snap.segmentAngles?.leftUpper?.degrees).toBeCloseTo(-30);
  const record=summarizeSession([snap],DEFAULT_TASK_PROFILE,1,'video-upload',{attemptedSamples:1});
  expect(record.analysisVersion).toBe('field-qa-v7');
  // Peak angles track original scoring values
  expect(record.peakAngles?.trunkPitchSigned).toBeCloseTo(-25);
  expect(record.provisional).toBe(true);
 });
 it('exports only distinct peak coordinates with empty independent reference fields',()=>{
  const p=pose(35,45,0),sample=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p})!;
  const frames=[0,1,2].map(i=>({...sample,sampleIndex:i,timestamp:i*1000/3}));
  const record=summarizeSession(frames,DEFAULT_TASK_PROFILE,1,'video-upload',{attemptedSamples:3,assessor:'Private name',department:'Private department'});
  const capture=geometryCapture(record);
  expect(capture.frames.length).toBe(1);expect(capture.frames[0].landmarks).toHaveLength(33);expect(capture.frames[0].expected).toEqual({});
  expect(record.snapshots[1].geometryLandmarks).toBeUndefined();
  expect(JSON.stringify(capture)).not.toContain('Private');
 });
 it('neutral extension remains zero instead of a fitted positive intercept',()=>{
  const p=stand(),snap=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p})!;
  expect(snap.angles.leftLowerArm).toBeCloseTo(0);expect(snap.angles.rightLowerArm).toBeCloseTo(0);
  expect(snap.segmentAngles?.leftElbow?.degrees).toBeCloseTo(0);
 });
 it('manual static overrides do not erase original geometric evidence',()=>{
  const p=pose(0,-35,0);const s=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p,manual:{leftUpperArm:-20}})!;
  expect(s.angles._p2s?.leftUpperSigned).toBe(-20);expect(s.angles.leftUpperArm).toBe(20);expect(s.segmentAngles?.leftUpper?.degrees).toBeCloseTo(-35);
  expect(s.jointEvidence?.leftUpperArm.source).toBe('manual');
 });
});

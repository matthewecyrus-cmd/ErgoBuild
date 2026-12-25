import assert from 'node:assert/strict';
import {test} from 'node:test';
import {measureBody,measureMediaPipeWorld,jointFlexion} from '../client/src/lib/measurement-core.ts';
import {rulaArmLowerFlexion,rulaForceScore,scoreRulaBilateral,scoreRulaSide,revisedStrainIndex} from '../client/src/lib/measurement-scoring.ts';
const close=(x,y,tol=1e-6)=>assert.ok(x!==null&&Math.abs(x-y)<=tol,`${x} != ${y}`);
const body={leftHip:[-1,0,0],rightHip:[1,0,0],leftShoulder:[-1,2,0],rightShoulder:[1,2,0],
 leftElbow:[-1,1,0],rightElbow:[1,1,0],leftWrist:[-1,0,0],rightWrist:[1,1,1]};
test('independent elbow flexion; 0 straight, 90 bent',()=>{
 const m=measureBody(body,[0,1,0]);close(m.leftElbow,0);close(m.rightElbow,90);close(m.leftElevation,0);
});
test('missing or zero-length segments never produce neutral angles',()=>{
 assert.equal(jointFlexion([0,0,0],[0,0,0],[1,0,0]),null);
 assert.equal(jointFlexion([NaN,0,0],[2,0,0],[1,0,0]),null);
 const m=measureBody({...body,leftWrist:undefined});assert.equal(m.leftElbow,null);close(m.rightElbow,90);
});
test('pelvis rotation invariant to rigid rotation and translation',()=>{
 const a=Math.PI/6;const s={...body,leftShoulder:[-Math.cos(a),2,Math.sin(a)],rightShoulder:[Math.cos(a),2,-Math.sin(a)]};
 const rot=measureBody(s).trunkRotation;close(Math.abs(rot),30);
 const transformed=Object.fromEntries(Object.entries(s).map(([k,[x,y,z]])=>[k,[z+3,y-2,-x+5]]));
 close(measureBody(transformed).trunkRotation,rot);
 const tilted=Object.fromEntries(Object.entries(s).map(([k,[x,y,z]])=>[k,[x,z,-y]]));close(measureBody(tilted).trunkRotation,rot);
});
test('signed pitch and explicit gravity',()=>{
 assert.equal(measureBody(body).trunkPitch,null);
 const f=measureBody({...body,leftShoulder:[-1,2,1],rightShoulder:[1,2,1]},[0,1,0]);
 const b=measureBody({...body,leftShoulder:[-1,2,-1],rightShoulder:[1,2,-1]},[0,1,0]);
 close(f.trunkPitch,Math.atan(.5)*180/Math.PI);close(b.trunkPitch,-f.trunkPitch);
});
test('no fabricated shrug, wrist, neck, support',()=>{
 const m=measureBody({...body,leftHand:[-1,-1,0]});close(m.leftWristBend,0);
 for(const k of ['leftWristFlexion','leftShoulderRaised','rightShoulderRaised','neckFlexion','legSupport'])assert.equal(m[k],null);
});
test('MediaPipe adapter reflects y and respects confidence independently',()=>{
 const ids={leftHip:23,rightHip:24,leftShoulder:11,rightShoulder:12,leftElbow:13,rightElbow:14,leftWrist:15,rightWrist:16};
 const lm=[];for(const [key,id]of Object.entries(ids)){const [x,y,z]=body[key];lm[id]={x,y:-y,z,visibility:.9};}
 close(measureMediaPipeWorld(lm,{gravityUp:[0,1,0]}).trunkPitch,0);
 lm[15].visibility=.1;const m=measureMediaPipeWorld(lm,{minVisibility:.65});assert.equal(m.leftElbow,null);close(m.rightElbow,90);
});
const arm={upperArm:1,lowerArm:1,wrist:1,wristTwist:1,muscle:0,force:0};
const torso={neck:1,trunk:1,legs:1,muscle:0,force:0};
test('RULA lower arm boundaries and no missing modifiers',()=>{
 assert.equal(rulaArmLowerFlexion(60,false),1);assert.equal(rulaArmLowerFlexion(100,false),1);
 assert.equal(rulaArmLowerFlexion(59.99,false),2);assert.equal(rulaArmLowerFlexion(101,true),3);assert.equal(rulaArmLowerFlexion(80,null),null);
});
test('RULA separate side and twist; missing side means incomplete',()=>{
 assert.equal(scoreRulaSide(arm,torso).finalScore,1);assert.equal(scoreRulaSide({...arm,wristTwist:2},torso).scoreA,2);
 const r=scoreRulaBilateral(arm,{upperArm:6,lowerArm:3,wrist:4,wristTwist:2,muscle:1,force:3},torso);
 assert.equal(r.worstSide,'right');assert.equal(r.left.finalScore,1);assert.equal(r.right.finalScore,5);
 const bad=scoreRulaBilateral(arm,{...arm,wristTwist:null},torso);assert.equal(bad.worstScore,null);assert.equal(bad.complete,false);assert.equal(bad.left.finalScore,1);
});
test('worksheet lookup golden cells',()=>{
 assert.equal(scoreRulaSide({...arm,lowerArm:2,wrist:2,wristTwist:2},torso).scoreA,3);
 assert.equal(scoreRulaSide({...arm,upperArm:6,wrist:3},torso).scoreA,8);
 assert.equal(scoreRulaSide(arm,{...torso,neck:2,trunk:2,legs:1}).scoreB,3);
 assert.equal(scoreRulaSide(arm,{...torso,neck:6,trunk:4,legs:1}).scoreB,9);
 assert.equal(scoreRulaSide({...arm,upperArm:2,lowerArm:1,wrist:2},{...torso,neck:1,trunk:4}).finalScore,5);
 assert.equal(scoreRulaSide({...arm,force:NaN},torso),null);
});
test('RULA rapid load 3 regardless of mass',()=>{
 assert.equal(rulaForceScore(.5,true,false),3);assert.equal(rulaForceScore(11,false,false),3);
 assert.equal(rulaForceScore(5,false,true),2);assert.equal(rulaForceScore(-1,false,false),null);
});
const rsiInput={intensityFractionMVC:.3,effortsPerMin:15,durationPerExertionSeconds:2,wristFlexionDegrees:60,hoursPerDay:4};
test('RSI matches published multipliers and penalizes extension',()=>{
 const r=revisedStrainIndex(rsiInput);close(r.IM,3.71,.01);close(r.EM,3.85,.01);close(r.DM,1.07,.01);close(r.PM,1.86,.01);close(r.HM,.77,.01);
 close(revisedStrainIndex({...rsiInput,wristFlexionDegrees:-60}).PM,1.25,.01);
 close(revisedStrainIndex({...rsiInput,wristFlexionDegrees:-15}).PM,1);
 for(const key of Object.keys(rsiInput))assert.equal(revisedStrainIndex({...rsiInput,[key]:NaN}),null);
 assert.equal(revisedStrainIndex({...rsiInput,durationPerExertionSeconds:60}),null);
});
test('actual app snapshot contains unscored candidate only on world path',async()=>{
 const {registerHooks}=await import('node:module');
 const hooks=registerHooks({resolve(specifier,context,next){
  try{return next(specifier,context);}catch(e){
   if(specifier.startsWith('./')&&!specifier.endsWith('.ts'))return next(specifier+'.ts',context);throw e;
  }
 }});
 try{
  const {computeSnapshot,DEFAULT_TASK_PROFILE,calcRULA,calcREBA}=await import('../client/src/lib/ergo-engine.ts');
  const lm=Array.from({length:33},(_,i)=>({x:i%2?-.1:.1,y:-1-i*.02,z:.02*i,visibility:.99}));
  const ids={leftHip:23,rightHip:24,leftShoulder:11,rightShoulder:12,leftElbow:13,rightElbow:14,leftWrist:15,rightWrist:16};
  for(const [k,id]of Object.entries(ids)){const [x,y,z]=body[k];lm[id]={x:x*.1,y:-y*.1,z:z*.1,visibility:.99};}
  const snap=computeSnapshot(lm,DEFAULT_TASK_PROFILE,undefined,true);assert.ok(snap);
  close(snap.measurementCandidate.leftElbow,0);close(snap.measurementCandidate.rightElbow,90);assert.equal(snap.measurementCandidate.trunkPitch,null);
  assert.equal(snap.rula.score,calcRULA(snap.angles,DEFAULT_TASK_PROFILE,snap.rula.confidence).score);
  assert.equal(snap.reba.score,calcREBA(snap.angles,DEFAULT_TASK_PROFILE,snap.reba.confidence).score);
  assert.equal(snap.nioshCandidate,undefined);
  const liftTask={...DEFAULT_TASK_PROFILE,rnleInput:{units:"metric",load:10,frequency:.2,duration:"short",coupling:"good",applicabilityConfirmed:true,durationConfirmed:true,significantDestinationControl:false,origin:{horizontal:25,vertical:75,asymmetry:0},destination:{vertical:100}}};
  const lift=computeSnapshot(lm,liftTask,undefined,true);assert.ok(lift);close(lift.nioshCandidate.recommendedWeightLimit,23);assert.equal(lift.niosh.score,snap.niosh.score);assert.equal(lift.overallScore,snap.overallScore);
  const img=computeSnapshot(lm,DEFAULT_TASK_PROFILE,undefined,false);assert.ok(img);assert.equal(img.measurementCandidate,undefined);
 }finally{hooks.deregister();}
});

import {scoreRebaSide,scoreRebaBilateral,rebaForceScore,rebaActivityScore} from '../client/src/lib/measurement-scoring.ts';
const ra={upperArm:1,lowerArm:1,wrist:1,coupling:0};
const rb={neck:1,trunk:1,legs:1,force:0,activity:0};
test('REBA table min/max and all activity modifiers',()=>{
 assert.equal(scoreRebaSide(ra,rb).finalScore,1);
 const x=scoreRebaSide({upperArm:6,lowerArm:2,wrist:3,coupling:3},{neck:3,trunk:5,legs:4,force:3,activity:3});
 assert.deepEqual(x,{scoreA:12,scoreB:12,scoreC:12,finalScore:15,actionLevel:4});
 assert.equal(rebaActivityScore(true,true,true),3);assert.equal(rebaActivityScore(false,null,true),null);
});
test('REBA force bands differ from RULA; no unknown shock default',()=>{
 assert.equal(rebaForceScore(4.99,false),0);assert.equal(rebaForceScore(5,false),1);
 assert.equal(rebaForceScore(10,false),1);assert.equal(rebaForceScore(10.01,true),3);assert.equal(rebaForceScore(5,null),null);
});
test('REBA worksheet golden cells and worked example',()=>{
 assert.equal(scoreRebaSide({...ra,upperArm:3,lowerArm:2},{...rb,force:2}).finalScore,3);
 assert.equal(scoreRebaSide(ra,{...rb,trunk:3,legs:2}).scoreA,4);
 assert.equal(scoreRebaSide({...ra,wrist:3},rb).scoreB,2);
 assert.equal(scoreRebaSide({...ra,upperArm:5,lowerArm:2,wrist:3,coupling:1},{...rb,trunk:5,neck:3,legs:4,force:2}).scoreA,11);
 const x=scoreRebaSide({...ra,upperArm:4,lowerArm:2,wrist:2,coupling:3},{...rb,trunk:3,neck:2,legs:2});
 assert.equal(x.scoreA,5);assert.equal(x.scoreB,9);assert.equal(x.finalScore,9);
});
test('REBA preserves incomplete bilateral scores',()=>{
 const x=scoreRebaBilateral(ra,{...ra,coupling:null},rb);
 assert.equal(x.left.finalScore,1);assert.equal(x.right,null);assert.equal(x.worstScore,null);assert.equal(x.complete,false);
 assert.equal(scoreRebaSide(ra,{...rb,activity:NaN}),null);
});

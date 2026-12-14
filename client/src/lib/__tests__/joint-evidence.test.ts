import {describe,it,expect} from 'vitest';
import {directionAngle,headPitch,matchHands,validManual,poseEvidence} from '../joint-evidence';
import {computeSnapshot,DEFAULT_TASK_PROFILE,summarizeSession,buildBodyRegions} from '../ergo-engine';
function upright(){
 const p=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:1}));
 for(const [side,x] of [[0,-.2],[1,.2]]){
 for(const [i,y] of [[11,1.5],[13,1.2],[15,.9],[17,.8],[19,.8],[23,1],[25,.5],[27,0]])p[i+side]={x,y,z:0,visibility:1};
 p[7+side]={x:x/2,y:1.7,z:0,visibility:1};
 }
 p[0]={x:0,y:1.7,z:.08,visibility:1};
 p[2]={x:-.04,y:1.75,z:.08,visibility:1};p[5]={x:.04,y:1.75,z:.08,visibility:1};
 p[9]={x:-.03,y:1.65,z:.08,visibility:1};p[10]={x:.03,y:1.65,z:.08,visibility:1};
 return p;
}
describe('Field QA v4 joint evidence',()=>{
 it('rejects degenerate vectors and separates pitch from neck translation',()=>{
   expect(directionAngle({x:0,y:0,z:0},{x:1,y:0,z:0})).toBeUndefined();
   const p=upright();expect(headPitch(p)?.relative).toBeCloseTo(0);
   p[2].z=.04;p[5].z=.04;p[9].z=.12;p[10].z=.12;
   expect(headPitch(p)?.relative).toBeLessThan(-30);
   p[2].visibility=.2;expect(headPitch(p)).toBeUndefined();
 });
 it('associates palm landmarks with the correct wrist and rejects ambiguous matches',()=>{
   const p=upright().map(l=>({...l,x:l.x+.5,y:1-l.y/2,z:0}));
   const w=p[15], hand=Array.from({length:21},()=>({...w}));
   const world=upright().map(l=>({...l,y:-l.y}));
   const wh=Array.from({length:21},()=>({x:0,y:0,z:0}));
   for(const i of [5,9,13,17]){hand[i].y+=.05;wh[i].y=.06;}
   const m=matchHands({landmarks:[hand],worldLandmarks:[wh]},p,world,800,1000);
   expect(m.left?.bend).toBeCloseTo(0);
   expect(m.right).toBeUndefined();
   p[16]={...p[15]};p[14]={...p[13]};
   expect(matchHands({landmarks:[hand],worldLandmarks:[wh]},p,world,800,1000)).toEqual({});
 });
 it('marks absent hands for review instead of claiming neutral wrists',()=>{
   const p=upright();const snap=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p})!;
   expect(snap).not.toBeNull();expect(snap.jointEvidence?.leftWrist.source).toBe('unavailable');
   expect(snap.rula.reviewRange![0]).toBeLessThanOrEqual(snap.rula.score);
   expect(snap.rula.reviewRange![1]).toBeGreaterThanOrEqual(snap.rula.score);
   expect(buildBodyRegions([snap]).some(r=>r.region.endsWith('Wrist'))).toBe(false);
   const record=summarizeSession([snap],DEFAULT_TASK_PROFILE,1,'video-upload',{attemptedSamples:1});
   expect(record.trackingCoveragePct).toBe(100);expect(record.provisional).toBe(true);
   expect(record.scoreReview?.handMatches.left).toBe(0);
 });
 it('uses explicit static overrides and keeps left/right scoring separate',()=>{
   const p=upright();const snap=computeSnapshot(p,DEFAULT_TASK_PROFILE,undefined,true,{image:p,manual:{leftWrist:0,rightWrist:35,leftLowerArm:90,rightLowerArm:10,leftUpperArm:10,rightUpperArm:110,neckRelativeSigned:-20}})!;
   expect(snap.angles.leftWrist).toBe(0);expect(snap.angles.rightWrist).toBe(35);
   expect(snap.jointEvidence?.leftWrist.source).toBe('manual');
   expect(snap.angles._p2s?.neckRelativeSigned).toBe(-20);
   expect(snap.rula.score).toBe(Math.max(snap.rula.components.leftScore,snap.rula.components.rightScore));
   expect(snap.rula.selectedSide).toBe('right');
   expect(validManual('leftWrist',NaN)).toBe(false);
   expect(validManual('leftWrist',120)).toBe(false);
   expect(validManual('neckRelativeSigned',-20)).toBe(true);
 });
 it('uses minimum landmark visibility, not an average body score',()=>{
   const p=upright();p[13].visibility=.2;const q=poseEvidence(p,true);
   expect(q.leftLowerArm.review).toBe(true);expect(q.rightLowerArm.review).toBe(false);
 });
});

import type { P2SAngles } from './pose2sim-engine';
import {scoreRula,scoreReba,rulaPosture,rebaPosture,rulaForce,rebaForce,rulaMuscle,rebaActivity,type ObservedPosture,type LoadMode} from './worksheet-scoring';
export type Side='left'|'right';
/** Task-wide assessor inputs. Omitted fields are unknown, not confirmed false.
 * Any video result using estimated posture remains provisional. */
export interface WorksheetContext {
 heldSecondsA?:number;heldSecondsB?:number;heldSecondsREBA?:number;
 rulaRepetitionsA?:number;rulaRepetitionsB?:number;rebaSmallRangeReps?:number;
 loadMode?:LoadMode;shock?:boolean;rapidOrUnstable?:boolean;
 rulaForceA?:number;rulaForceB?:number;rebaLoadForce?:number;rebaCoupling?:number;
 /** Posture-specific overrides apply only to a single confirmed static posture. */
 staticPosture?:Partial<Record<Side,Partial<ObservedPosture>>>;
}
interface TaskInputs {loadWeight:number;repRate:number;coupling:'good'|'fair'|'poor';seatedSupport?:boolean;worksheet?:WorksheetContext}
function nonnegative(v:number|undefined,fallback=0){return typeof v==='number'&&Number.isFinite(v)&&v>=0?v:fallback;}
function choice(v:number|undefined,min:number,max:number,fallback:number){return typeof v==='number'&&Number.isInteger(v)&&v>=min&&v<=max?v:fallback;}
export function observedCandidate(p:P2SAngles,task:TaskInputs,side?:Side,extra?:Partial<ObservedPosture>):ObservedPosture{
 // CV supplies magnitude-only trunk/upper-arm bend: do not invent a direction.
 // Unavailable modifiers are zero in the candidate; their uncertainty is
 // explicit in the result. Assessor overrides can supply signed angles.
 const estimated:ObservedPosture={
  upper:p.upperSigned??Math.abs(p.ua),elbow:Math.abs(p.la),wrist:Math.abs(p.wr),
  neck:p.neckRelativeSigned??Math.abs(p.nf),trunk:p.trunkPitchSigned??Math.abs(p.tf),knee:Math.abs(p.kneeFlex),
  shoulderRaised:p.shoulderRaised,armAbducted:p.armAbducted,armRotated:false,armSupported:false,gravityAssisted:false,
  forearmAcrossOrOutside:p.laCross,wristDeviated:p.wrBent,wristTwisted:false,wristEndRange:false,
  neckTwisted:Math.abs(p.headTwistSigned??0)>20,neckSideBent:Math.abs(p.ns)>15,trunkTwisted:Math.abs(p.trunkRot)>20,trunkSideBent:Math.abs(p.ts)>10,
  seated:task.seatedSupport===true,trunkSupported:false,legsBalanced:task.seatedSupport===true||p.bilateral
 };
 const defined=(p:Partial<ObservedPosture>|undefined)=>Object.fromEntries(Object.entries(p??{}).filter(([,v])=>v!==undefined)) as Partial<ObservedPosture>;
 return {...estimated,...defined(side?task.worksheet?.staticPosture?.[side]:undefined),...defined(extra)};
}
export function candidateRula(p:P2SAngles,task:TaskInputs,side?:Side,extra?:Partial<ObservedPosture>){
 const w=task.worksheet??{};
 const force=rulaForce(nonnegative(task.loadWeight),w.loadMode==='static-or-repeated'?'static-or-repeated':'intermittent',w.shock===true);
 const posture=observedCandidate(p,task,side,extra);
 return scoreRula({...rulaPosture(posture),
  muscleA:rulaMuscle(nonnegative(w.heldSecondsA),nonnegative(w.rulaRepetitionsA,nonnegative(task.repRate))),
  muscleB:rulaMuscle(nonnegative(w.heldSecondsB),nonnegative(w.rulaRepetitionsB,nonnegative(task.repRate))),
  forceA:choice(w.rulaForceA,0,3,force),forceB:choice(w.rulaForceB,0,3,force)});
}
export function candidateReba(p:P2SAngles,task:TaskInputs,side?:Side,extra?:Partial<ObservedPosture>){
 const w=task.worksheet??{};
 return scoreReba({...rebaPosture(observedCandidate(p,task,side,extra)),
  force:choice(w.rebaLoadForce,0,3,rebaForce(nonnegative(task.loadWeight),w.shock===true)),
  coupling:choice(w.rebaCoupling,0,3,task.coupling==='poor'?2:task.coupling==='fair'?1:0),
  activity:rebaActivity(nonnegative(w.heldSecondsREBA),nonnegative(w.rebaSmallRangeReps),w.rapidOrUnstable===true)});
}

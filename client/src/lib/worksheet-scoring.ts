/**
 * Source-based calculators. No dependency on landmarks, task profile, UI or CV.
 * RULA McAtamney & Corlett (1993), pp. 93–96, Tables 1–2 / Fig. 6.
 * REBA Hignett & McAtamney (2000), pp. 202–205, Tables 1–4.
 * RSI Garg, Moore & Kapellusch (2017), pp. 916–917, Eqs. 1–6.
 * Source links and boundary conventions: ASSESSMENT_METHODS.md.
 */
const integer=(n:number,min:number,max:number,name:string)=>{
 if(!Number.isInteger(n)||n<min||n>max)throw new RangeError(name+' must be an integer '+min+'–'+max);
 return n;
};
const finite=(n:number,name:string)=>{if(!Number.isFinite(n))throw new RangeError(name+' must be finite');return n;};
const flag=(x:boolean)=>{if(typeof x!=='boolean')throw new TypeError('Worksheet modifier must be boolean');return Number(x);};
const limit=(n:number,max:number)=>Math.max(1,Math.min(max,n));
const parse=(rows:string[])=>rows.map(row=>row.split(' ').map(Number));
// RULA Table A: rows UA x LA; columns wrist x twist. Original journal values.
const RA=parse([
 '1 2 2 2 2 3 3 3','2 2 2 2 3 3 3 3','2 3 3 3 3 3 4 4',
 '2 3 3 3 3 4 4 4','3 3 3 3 3 4 4 4','3 4 4 4 4 4 5 5',
 '3 3 4 4 4 4 5 5','3 4 4 4 4 4 5 5','4 4 4 4 4 5 5 5',
 '4 4 4 4 4 5 5 5','4 4 4 4 4 5 5 5','4 4 4 5 5 5 6 6',
 '5 5 5 5 5 6 6 7','5 6 6 6 6 7 7 7','6 6 6 7 7 7 7 8',
 '7 7 7 7 7 8 8 9','8 8 8 8 8 9 9 9','9 9 9 9 9 9 9 9']);
const RB=parse([
 '1 3 2 3 3 4 5 5 6 6 7 7','2 3 2 3 4 5 5 5 6 7 7 7',
 '3 3 3 4 4 5 5 6 6 7 7 7','5 5 5 6 6 7 7 7 7 7 8 8',
 '7 7 7 7 7 8 8 8 8 8 8 8','8 8 8 8 8 8 8 9 9 9 9 9']);
const RC=parse(['1 2 3 3 4 5 5','2 2 3 4 4 5 5','3 3 3 4 4 5 6','3 3 3 4 5 6 6','4 4 4 5 6 7 7','4 4 5 6 6 7 7','5 5 6 6 7 7 7','5 5 6 7 7 7 7']);
const EA=parse(['1 2 3 4 1 2 3 4 3 3 5 6','2 3 4 5 3 4 5 6 4 5 6 7','2 4 5 6 4 5 6 7 5 6 7 8','3 5 6 7 5 6 7 8 6 7 8 9','4 6 7 8 6 7 8 9 7 8 9 9']);
const EB=parse(['1 2 2 1 2 3','1 2 3 2 3 4','3 4 5 4 5 5','4 5 5 5 6 7','6 7 8 7 8 8','7 8 8 8 9 9']);
const EC=parse(['1 1 1 2 3 3 4 5 6 7 7 7','1 2 2 3 4 4 5 6 6 7 7 8','2 3 3 3 4 5 6 7 7 8 8 8','3 4 4 4 5 6 7 8 8 9 9 9','4 4 4 5 6 7 8 8 9 9 9 9','6 6 6 7 8 8 9 9 10 10 10 10','7 7 7 8 9 9 9 10 10 11 11 11','8 8 8 9 10 10 10 10 10 11 11 11','9 9 9 10 10 10 11 11 11 12 12 12','10 10 10 11 11 11 11 12 12 12 12 12','11 11 11 11 12 12 12 12 12 12 12 12','12 12 12 12 12 12 12 12 12 12 12 12']);
export const rulaA=(ua:number,la:number,wr:number,tw:number)=>RA[(integer(ua,1,6,'upper arm')-1)*3+integer(la,1,3,'lower arm')-1][(integer(wr,1,4,'wrist')-1)*2+integer(tw,1,2,'twist')-1];
export const rulaB=(nk:number,tr:number,lg:number)=>RB[integer(nk,1,6,'neck')-1][(integer(tr,1,6,'trunk')-1)*2+integer(lg,1,2,'legs')-1];
export const rulaC=(a:number,b:number)=>RC[Math.min(8,integer(a,1,13,'group C'))-1][Math.min(7,integer(b,1,13,'group D'))-1];
export const rebaA=(tr:number,nk:number,lg:number)=>EA[integer(tr,1,5,'trunk')-1][(integer(nk,1,3,'neck')-1)*4+integer(lg,1,4,'legs')-1];
export const rebaB=(ua:number,la:number,wr:number)=>EB[integer(ua,1,6,'upper arm')-1][(integer(la,1,2,'lower arm')-1)*3+integer(wr,1,3,'wrist')-1];
export const rebaC=(a:number,b:number)=>EC[integer(a,1,12,'score A')-1][integer(b,1,12,'score B')-1];
export interface RulaWorksheet {ua:number;la:number;wr:number;tw:number;nk:number;tr:number;lg:number;muscleA:number;muscleB:number;forceA:number;forceB:number}
export function scoreRula(w:RulaWorksheet){
 const poseScoreA=rulaA(w.ua,w.la,w.wr,w.tw),poseScoreB=rulaB(w.nk,w.tr,w.lg);
 const wristArmScore=poseScoreA+integer(w.muscleA,0,1,'muscle A')+integer(w.forceA,0,3,'force A');
 const neckTrunkLegScore=poseScoreB+integer(w.muscleB,0,1,'muscle B')+integer(w.forceB,0,3,'force B');
 return {...w,poseScoreA,poseScoreB,wristArmScore,neckTrunkLegScore,fs:rulaC(wristArmScore,neckTrunkLegScore)};
}
export interface RebaWorksheet {ua:number;la:number;wr:number;nk:number;tr:number;lg:number;force:number;coupling:number;activity:number}
export function scoreReba(w:RebaWorksheet){
 const postureScoreA=rebaA(w.tr,w.nk,w.lg),postureScoreB=rebaB(w.ua,w.la,w.wr);
 const scoreA=postureScoreA+integer(w.force,0,3,'force'),scoreB=postureScoreB+integer(w.coupling,0,3,'coupling');
 return {...w,postureScoreA,postureScoreB,scoreA,scoreB,fs:rebaC(scoreA,scoreB)+integer(w.activity,0,3,'activity')};
}
export type LoadMode='intermittent'|'static-or-repeated';
export const rulaForce=(kg:number,mode:LoadMode,shock:boolean)=>{
 finite(kg,'load');if(kg<0)throw new RangeError('negative load');if(!['intermittent','static-or-repeated'].includes(mode))throw new RangeError('load mode');
 if(flag(shock))return 3;
 if(kg<2)return 0;
 return kg<=10?(mode==='intermittent'?1:2):(mode==='intermittent'?2:3);
};
export const rebaForce=(kg:number,shock:boolean)=>{finite(kg,'load');if(kg<0)throw new RangeError('negative load');return (kg<5?0:kg<=10?1:2)+flag(shock);};
export const rulaMuscle=(heldSeconds:number,reps:number)=>{finite(heldSeconds,'held seconds');finite(reps,'repetitions');if(heldSeconds<0||reps<0)throw new RangeError('negative activity');return Number(heldSeconds>60||reps>4);};
export const rebaActivity=(heldSeconds:number,smallRangeReps:number,rapidOrUnstable:boolean)=>{finite(heldSeconds,'held seconds');finite(smallRangeReps,'repetitions');if(heldSeconds<0||smallRangeReps<0)throw new RangeError('negative activity');return Number(heldSeconds>60)+Number(smallRangeReps>4)+flag(rapidOrUnstable);};
export interface ObservedPosture {
 /** Signed flexion, negative extension; elbow/knee 0 = straight. */
 upper:number;elbow:number;wrist:number;neck:number;trunk:number;knee:number;
 shoulderRaised:boolean;armAbducted:boolean;armRotated:boolean;armSupported:boolean;gravityAssisted:boolean;
 forearmAcrossOrOutside:boolean;wristDeviated:boolean;wristTwisted:boolean;wristEndRange:boolean;
 neckTwisted:boolean;neckSideBent:boolean;trunkTwisted:boolean;trunkSideBent:boolean;
 seated:boolean;trunkSupported:boolean;legsBalanced:boolean;
}
function checkPosture(p:ObservedPosture){
 for(const key of ['upper','elbow','wrist','neck','trunk','knee'] as const)finite(p[key],key);
 if(p.elbow<0||p.elbow>180||p.knee<0||p.knee>180||Math.abs(p.upper)>180||Math.abs(p.wrist)>180||Math.abs(p.neck)>180||Math.abs(p.trunk)>180)throw new RangeError('angle out of range');
}
const upperBand=(a:number)=>a< -20?2:a<=20?1:a<=45?2:a<=90?3:4;
export function rulaPosture(p:ObservedPosture){
 checkPosture(p);
 return {ua:limit(upperBand(p.upper)+flag(p.shoulderRaised)+flag(p.armAbducted)-flag(p.armSupported),6),
 la:(p.elbow>=60&&p.elbow<=100?1:2)+flag(p.forearmAcrossOrOutside),
 wr:(p.wrist===0?1:Math.abs(p.wrist)<=15?2:3)+flag(p.wristDeviated),tw:1+flag(p.wristEndRange),
 nk:(p.neck<0?4:p.neck<=10?1:p.neck<=20?2:3)+flag(p.neckTwisted)+flag(p.neckSideBent),
 tr:(p.seated&&p.trunkSupported?1:p.trunk===0?1:Math.abs(p.trunk)<=20?2:Math.abs(p.trunk)<=60?3:4)+flag(p.trunkTwisted)+flag(p.trunkSideBent),
 lg:p.legsBalanced?1:2};
}
export function rebaPosture(p:ObservedPosture){
 checkPosture(p);
 return {ua:limit(upperBand(p.upper)+flag(p.shoulderRaised)+flag(p.armAbducted||p.armRotated)-flag(p.armSupported||p.gravityAssisted),6),
 la:p.elbow>=60&&p.elbow<=100?1:2,wr:(Math.abs(p.wrist)<=15?1:2)+flag(p.wristDeviated||p.wristTwisted),
 nk:(p.neck<0||p.neck>20?2:1)+flag(p.neckTwisted||p.neckSideBent),
 tr:(p.trunk===0?1:Math.abs(p.trunk)<=20?2:p.trunk<0||p.trunk<=60?3:4)+flag(p.trunkTwisted||p.trunkSideBent),
 lg:(p.legsBalanced||p.seated?1:2)+(p.seated?0:p.knee>60?2:p.knee>=30?1:0)};
}
export interface RevisedStrainInputs {intensity:number;effortsPerMinute:number;secondsPerEffort:number;wristFlexion:number;hoursPerDay:number}
export function revisedStrainIndex(x:RevisedStrainInputs){
 const {intensity:I,effortsPerMinute:E,secondsPerEffort:D,wristFlexion:P,hoursPerDay:H}=x;
 if(![I,E,D,P,H].every(Number.isFinite)||I<=0||I>1||E<=0||D<=0||E*D>60+1e-9||Math.abs(P)>90||H<=0||H>24)throw new RangeError('Invalid RSI input or exertion duty cycle over 100%');
 const IM=I<=.4?30*I**3-15.6*I**2+13*I+.4:36*I**3-33.3*I**2+24.77*I-1.86;
 const EM=E<=90?.1+.25*E:.00334*E**1.96;
 const DM=D<=60?.45+.31*D:19.17*Math.log(D)-59.44;
 const PM=P>=0?1.2*Math.exp(.009*P)-.2:-P<=30?1:1+.00028*(-P-30)**2;
 const HM=H<=.05?.2:.042*H+.09*Math.log(H)+.477;
 const score=IM*EM*DM*PM*HM;
 if(!Number.isFinite(score))throw new RangeError('RSI overflow');
 return {score,IM,EM,DM,PM,HM,aboveThreshold:score>10};
}

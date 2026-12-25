/** Independent scoring candidate (not a production switch).
 * RULA tables: Practical Ergonomics worksheet, readable copy
 * https://dllhclcl9i8fl.cloudfront.net/resources-materials/RULA.pdf
 * RSI: Garg, Moore & Kapellusch (2017), equations 1–6,
 * https://stacks.cdc.gov/view/cdc/203365/cdc_203365_DS1.pdf
 * Categories and task multipliers must be supplied; no favorable defaults.
 */
const A=[
 [1,2,2,2,2,3,3,3],[2,2,2,3,3,3,3,3],[2,3,3,3,3,4,4,4],
 [2,3,3,3,3,4,4,4],[3,3,3,3,4,4,4,4],[3,4,4,4,4,5,5,5],
 [3,3,4,4,4,4,5,5],[3,4,4,4,4,5,5,5],[4,4,4,4,5,5,5,5],
 [4,4,4,4,5,5,5,5],[4,4,4,4,5,5,6,6],[4,4,4,5,5,5,6,6],
 [5,5,5,5,5,6,6,7],[5,6,6,6,6,7,7,7],[6,6,6,7,7,7,7,8],
 [7,7,7,7,8,8,8,9],[8,8,8,8,9,9,9,9],[9,9,9,9,9,9,9,9]
];
const B=[
 [1,3,2,3,3,4,5,5,6,6,7,7],[2,3,3,3,4,4,5,5,6,6,7,7],
 [3,3,3,4,4,5,5,6,6,7,7,7],[5,5,5,6,6,7,7,7,7,8,8,8],
 [7,7,7,7,7,8,8,8,8,8,8,8],[8,8,8,8,8,8,9,9,9,9,9,9]
];
const C=[
 [1,2,3,3,4,5,5],[2,2,3,4,4,5,5],[3,3,3,4,5,5,6],
 [3,3,4,4,5,6,6],[4,4,4,5,6,7,7],[4,4,5,6,6,7,7],
 [5,5,6,6,7,7,7],[5,5,6,7,7,7,7]
];
type N=number|null|undefined;
const inRange=(x:N,l:number,h:number):x is number=>typeof x==='number'&&Number.isFinite(x)&&x>=l&&x<=h;
const category=(x:N,l:number,h:number):x is number=>inRange(x,l,h)&&Number.isInteger(x);
export type ArmComponents={upperArm:N;lowerArm:N;wrist:N;wristTwist:N;muscle:N;force:N};
export type BodyComponents={neck:N;trunk:N;legs:N;muscle:N;force:N};
export type RulaSideResult={scoreA:number;scoreB:number;finalScore:number;actionLevel:number};
export function rulaArmLowerFlexion(flexion:N,acrossOrOutside:boolean|null):number|null{
 if(!inRange(flexion,0,180)||typeof acrossOrOutside!=='boolean')return null;
 return (flexion>=60&&flexion<=100?1:2)+Number(acrossOrOutside);
}
export function rulaForceScore(loadKg:N,shocks:boolean|null,staticOrRepeated:boolean|null):number|null{
 if(!inRange(loadKg,0,Infinity)||typeof shocks!=='boolean'||typeof staticOrRepeated!=='boolean')return null;
 if(shocks||loadKg>10)return 3;
 if(loadKg<2)return 0;
 return staticOrRepeated?2:1;
}
export function scoreRulaSide(arm:ArmComponents,body:BodyComponents):RulaSideResult|null{
 if(!category(arm.upperArm,1,6)||!category(arm.lowerArm,1,3)||!category(arm.wrist,1,4)||
  !category(arm.wristTwist,1,2)||!category(arm.muscle,0,1)||!category(arm.force,0,3)||
  !category(body.neck,1,6)||!category(body.trunk,1,6)||!category(body.legs,1,2)||
  !category(body.muscle,0,1)||!category(body.force,0,3))return null;
 const scoreA=A[(arm.upperArm-1)*3+arm.lowerArm-1][(arm.wrist-1)*2+arm.wristTwist-1]+arm.muscle+arm.force;
 const scoreB=B[body.neck-1][(body.trunk-1)*2+body.legs-1]+body.muscle+body.force;
 const finalScore=C[Math.min(scoreA,8)-1][Math.min(scoreB,7)-1];
 return {scoreA,scoreB,finalScore,actionLevel:finalScore<=2?1:finalScore<=4?2:finalScore<=6?3:4};
}
export function scoreRulaBilateral(left:ArmComponents,right:ArmComponents,body:BodyComponents){
 const l=scoreRulaSide(left,body),r=scoreRulaSide(right,body);
 return {left:l,right:r,complete:!!(l&&r),worstScore:l&&r?Math.max(l.finalScore,r.finalScore):null,
  worstSide:l&&r?(l.finalScore===r.finalScore?'both':l.finalScore>r.finalScore?'left':'right'):null};
}
export type RSIInputs={intensityFractionMVC:N;effortsPerMin:N;durationPerExertionSeconds:N;wristFlexionDegrees:N;hoursPerDay:N};
export function revisedStrainIndex(input:RSIInputs){
 const {intensityFractionMVC:i,effortsPerMin:e,durationPerExertionSeconds:d,wristFlexionDegrees:p,hoursPerDay:h}=input;
 if(!inRange(i,Number.MIN_VALUE,1)||!inRange(e,Number.MIN_VALUE,Infinity)||!inRange(d,Number.MIN_VALUE,Infinity)||
  !inRange(p,-180,180)||!inRange(h,Number.MIN_VALUE,24)||e*d>60+1e-8)return null;
 const IM=i<=.4?30*i**3-15.6*i**2+13*i+.4:36*i**3-33.3*i**2+24.77*i-1.86;
 const EM=e<=90?.1+.25*e:.00334*e**1.96;
 const DM=d<=60?.45+.31*d:19.17*Math.log(d)-59.44;
 const PM=p>=0?1.2*Math.exp(.009*p)-.2:p>=-30?1:1+.00028*(-p-30)**2;
 const HM=h<=.05?.2:.042*h+.090*Math.log(h)+.477;
 const RSI=IM*EM*DM*PM*HM;
 if(!Number.isFinite(RSI)||RSI<0)return null;
 return {IM,EM,DM,PM,HM,RSI,abovePublishedCutoff:RSI>10};
}

/** REBA component-score lookup from a consistent worksheet transcription:
 * https://www.morganmaxwell.co.uk/wp-content/uploads/2018/05/Rapid-Entire-Body-Assessment-REBA-PDF-Worksheet.pdf
 * Hignett & McAtamney (2000), Applied Ergonomics 31, 201–205.
 * Inputs are final component scores INCLUDING method-specific posture modifiers.
 * Does not pretend that unknown neck/wrist/support/coupling can be inferred from an elbow angle.
 */
const REBA_A=[
 [1,2,3,4,1,2,3,4,3,3,5,6],
 [2,3,4,5,3,4,5,6,4,5,6,7],
 [2,4,5,6,4,5,6,7,5,6,7,8],
 [3,5,6,7,5,6,7,8,6,7,8,9],
 [4,6,7,8,6,7,8,9,7,8,9,9]
];
const REBA_B=[
 [1,2,2,1,2,3],[1,2,3,2,3,4],[3,4,5,4,5,5],
 [4,5,5,5,6,7],[6,7,8,7,8,8],[7,8,8,8,9,9]
];
const REBA_C=[
 [1,1,1,2,3,3,4,5,6,7,7,7],
 [1,2,2,3,4,4,5,6,6,7,7,8],
 [2,3,3,3,4,5,6,7,7,8,8,8],
 [3,4,4,4,5,6,7,8,8,9,9,9],
 [4,4,4,5,6,7,8,8,9,9,9,9],
 [6,6,6,7,8,8,9,9,10,10,10,10],
 [7,7,7,8,9,9,9,10,10,11,11,11],
 [8,8,8,9,10,10,10,10,10,11,11,11],
 [9,9,9,10,10,10,11,11,11,12,12,12],
 [10,10,10,11,11,11,11,12,12,12,12,12],
 [11,11,11,11,12,12,12,12,12,12,12,12],
 [12,12,12,12,12,12,12,12,12,12,12,12]
];
export type RebaArmComponents={upperArm:N;lowerArm:N;wrist:N;coupling:N};
export type RebaBodyComponents={neck:N;trunk:N;legs:N;force:N;activity:N};
export function rebaForceScore(loadKg:N,shockOrRapid:boolean|null):number|null{
 if(!inRange(loadKg,0,Infinity)||typeof shockOrRapid!=='boolean')return null;
 return (loadKg<5?0:loadKg<=10?1:2)+Number(shockOrRapid);
}
export function rebaActivityScore(staticOverMinute:boolean|null,repeatedSmallRange:boolean|null,rapidLargeOrUnstable:boolean|null):number|null{
 const fields=[staticOverMinute,repeatedSmallRange,rapidLargeOrUnstable];
 return fields.every(x=>typeof x==='boolean')?fields.reduce<number>((n,x)=>n+Number(x),0):null;
}
export function scoreRebaSide(arm:RebaArmComponents,body:RebaBodyComponents){
 if(!category(arm.upperArm,1,6)||!category(arm.lowerArm,1,2)||!category(arm.wrist,1,3)||!category(arm.coupling,0,3)||
  !category(body.neck,1,3)||!category(body.trunk,1,5)||!category(body.legs,1,4)||!category(body.force,0,3)||!category(body.activity,0,3))return null;
 const scoreA=REBA_A[body.trunk-1][(body.neck-1)*4+body.legs-1]+body.force;
 const scoreB=REBA_B[arm.upperArm-1][(arm.lowerArm-1)*3+arm.wrist-1]+arm.coupling;
 const scoreC=REBA_C[scoreA-1][scoreB-1];
 const finalScore=scoreC+body.activity;
 return {scoreA,scoreB,scoreC,finalScore,actionLevel:finalScore===1?0:finalScore<=3?1:finalScore<=7?2:finalScore<=10?3:4};
}
export function scoreRebaBilateral(left:RebaArmComponents,right:RebaArmComponents,body:RebaBodyComponents){
 const l=scoreRebaSide(left,body),r=scoreRebaSide(right,body);
 return {left:l,right:r,complete:!!(l&&r),worstScore:l&&r?Math.max(l.finalScore,r.finalScore):null,
 worstSide:l&&r?(l.finalScore===r.finalScore?'both':l.finalScore>r.finalScore?'left':'right'):null};
}

/**
 * Revised NIOSH Lifting Equation, DHHS 94-110 (rev. September 2021).
 * Metric units; no computer-vision or task-default inputs.
 * Sections 1.2, 1.3, 2.1 and Tables 5/7.
 * https://doi.org/10.26616/NIOSHPUB94110revised092021
 */
export type Duration='short'|'moderate'|'long';
export type Coupling='good'|'fair'|'poor';
export type LiftEndpoint={horizontalCm:number;verticalCm:number;asymmetryDeg:number};
export interface WorkPeriod {
  /** Continuous work session, including short intra-session light-work cycles
   * used in the special frequency procedure. */
  workMinutes:number;
  /** Light work or rest before next session; not heavy nonlifting work. */
  recoveryMinutes?:number;
}
export interface LiftInputs {
  applicability:'confirmed'|'excluded';
  significantControl:boolean;
  loadKg:number;
  origin:Partial<LiftEndpoint>;
  destination:Partial<LiftEndpoint>;
  coupling:Coupling;
  /** Average observed lifts/min across a representative 15-minute interval. */
  frequency:number;
  /** For intermittent lifting using special frequency procedure. */
  peakFrequency?:number;
  /** Chronological complete daily schedule for the assessed pattern. */
  periods:WorkPeriod[];
  standardRestConfirmed:boolean;
}
export type LiftDraft=Partial<LiftInputs>;
export const RNLE_LIMITATIONS=[
 'Only manual two-handed lifting/lowering of a stable object.',
 'No seated, kneeling or constrained-space lifting.',
 'No substantial concurrent carrying, pushing, pulling, climbing or other strenuous handling.',
 'No shovels, wheelbarrows, mechanical assistance or high-speed lifts (about 76 cm/s).',
 'Adequate footing (friction at least 0.4), normal environment and no unpredictable load/slip conditions.',
 'No more than 8 hours of lifting work; one representative single task, not multiple differing tasks.'
] as const;
const number=(v:unknown):v is number=>typeof v==='number'&&Number.isFinite(v);
const nonneg=(v:unknown):v is number=>number(v)&&v>=0;
const positive=(v:unknown):v is number=>number(v)&&v>0;
const table=[
 [0.2,1,1,.95,.95,.85,.85],
 [.5,.97,.97,.92,.92,.81,.81],
 [1,.94,.94,.88,.88,.75,.75],
 [2,.91,.91,.84,.84,.65,.65],
 [3,.88,.88,.79,.79,.55,.55],
 [4,.84,.84,.72,.72,.45,.45],
 [5,.80,.80,.60,.60,.35,.35],
 [6,.75,.75,.50,.50,.27,.27],
 [7,.70,.70,.42,.42,.22,.22],
 [8,.60,.60,.35,.35,.18,.18],
 [9,.52,.52,.30,.30,0,.15],
 [10,.45,.45,.26,.26,0,.13],
 [11,.41,.41,0,.23,0,0],
 [12,.37,.37,0,.21,0,0],
 [13,0,.34,0,0,0,0],
 [14,0,.31,0,0,0,0],
 [15,0,.28,0,0,0,0],
];
export function frequencyMultiplier(f:number,d:Duration,originHeight:number):number{
 if(!positive(f)||!nonneg(originHeight)||!['short','moderate','long'].includes(d))throw new RangeError('Invalid frequency input');
 const col=(d==='short'?1:d==='moderate'?3:5)+(originHeight>=75?1:0);
 // No interpolation beyond the last supported positive frequency.
 const max=table.reduce((m,row)=>row[col]>0?row[0]:m,0);
 if(f>max)return 0;
 if(f<=.2)return table[0][col];
 for(let i=1;i<table.length;i++){
  const lo=table[i-1],hi=table[i];
  if(f<=hi[0])return lo[col]+(hi[col]-lo[col])*(f-lo[0])/(hi[0]-lo[0]);
 }
 return 0;
}
/** Use a complete daily schedule. Inadequate rest is disregarded and work
 * sessions joined until the required recovery is reached. The final work
 * block needs no following recovery if no subsequent lifting occurs. */
export function classifyDuration(periods:WorkPeriod[]):{duration:Duration;totalWork:number;maxBlock:number}{
 if(!Array.isArray(periods)||!periods.length||periods.length>100)throw new RangeError('Enter daily lifting sessions');
 let block=0,maxBlock=0,totalWork=0;
 for(let i=0;i<periods.length;i++){
  const p=periods[i];
  if(!p||!positive(p.workMinutes)||p.workMinutes>480)throw new RangeError('Invalid work period');
  if(i<periods.length-1&&!nonneg(p.recoveryMinutes))throw new RangeError('Specify light-work recovery between sessions');
  if(p.recoveryMinutes!==undefined&&!nonneg(p.recoveryMinutes))throw new RangeError('Invalid recovery duration');
  block+=p.workMinutes;totalWork+=p.workMinutes;
  if(totalWork>480)throw new RangeError('More than eight hours of work');
  const enough=block<=60?(p.recoveryMinutes??0)>=block:block<=120?(p.recoveryMinutes??0)>=.3*block:false;
  if(enough||i===periods.length-1){maxBlock=Math.max(maxBlock,block);block=0;}
 }
 return {duration:maxBlock<=60?'short':maxBlock<=120?'moderate':'long',totalWork,maxBlock};
}
export function averageLiftFrequency(liftsIn15Minutes:number,actualActiveRate?:number){
 if(!Number.isInteger(liftsIn15Minutes)||liftsIn15Minutes<=0||!Number.isFinite(liftsIn15Minutes))throw new RangeError('Enter positive observed lift count');
 if(actualActiveRate!==undefined&&(!positive(actualActiveRate)||actualActiveRate>15||actualActiveRate<liftsIn15Minutes/15))throw new RangeError('Invalid intermittent lifting rate');
 return liftsIn15Minutes/15;
}
export interface EndpointResult {
 H:number;V:number;A:number;HM:number;VM:number;DM:number;AM:number;FM:number;CM:number;RWL:number;LI:number|null
}
export type LiftResult=
 | {status:'ok';origin:EndpointResult;destination?:EndpointResult;limiting:'origin'|'destination';duration:Duration;totalWork:number;maxBlock:number;frequency:number;RWL:number;LI:number}
 | {status:'outside-limits';origin:EndpointResult;destination?:EndpointResult;limiting:'origin'|'destination';duration:Duration;totalWork:number;maxBlock:number;frequency:number;RWL:0;LI:null;reason:string}
 | {status:'missing'|'excluded'|'invalid';reason:string};
function endpoint(e:LiftEndpoint,D:number,FM:number,load:number,c:Coupling):EndpointResult{
 const H=e.horizontalCm,V=e.verticalCm,A=Math.abs(e.asymmetryDeg);
 const HM=H>63?0:Math.min(1,25/Math.max(25,H));
 const VM=V>175?0:1-.003*Math.abs(V-75);
 const DM=D>175?0:Math.min(1,.82+4.5/Math.max(25,D));
 const AM=A>135?0:1-.0032*A;
 const CM=c==='good'?1:c==='fair'?(V>=75?1:.95):.90;
 const RWL=23*HM*VM*DM*AM*FM*CM;
 return {H,V,A,HM,VM,DM,AM,FM,CM,RWL,LI:RWL>0?load/RWL:null};
}
function endpointComplete(e:Partial<LiftEndpoint>|undefined):e is LiftEndpoint{
 return !!e&&number(e.horizontalCm)&&number(e.verticalCm)&&number(e.asymmetryDeg);
}
export function calculateLift(x:LiftDraft|undefined):LiftResult{
 if(!x)return {status:'missing',reason:'No independent RNLE task measurements entered.'};
 if(x.applicability==='excluded')return {status:'excluded',reason:'Assessor identified a condition outside RNLE scope.'};
 if(x.applicability!=='confirmed')return {status:'missing',reason:'Confirm all RNLE applicability conditions.'};
 if(typeof x.significantControl!=='boolean'||!number(x.loadKg)||!number(x.frequency)||!endpointComplete(x.origin)||!number(x.destination?.verticalCm)||!Array.isArray(x.periods)||!x.coupling)return {status:'missing',reason:'Complete the measured load, origin/destination geometry, coupling, frequency, and work schedule.'};
 if(x.significantControl&&!endpointComplete(x.destination))return {status:'missing',reason:'Significant destination control requires measured destination reach and asymmetry.'};
 const o=x.origin,d=x.destination!;
 if(!positive(x.loadKg)||!positive(x.frequency)||!nonneg(o.horizontalCm)||!nonneg(o.verticalCm)||!nonneg(d.verticalCm)||!['good','fair','poor'].includes(x.coupling)||(x.significantControl&&!nonneg(d.horizontalCm)))return {status:'invalid',reason:'Invalid load, geometry, frequency or coupling.'};
 let exposure:ReturnType<typeof classifyDuration>;
 try{exposure=classifyDuration(x.periods);}catch(e){return {status:'invalid',reason:e instanceof Error?e.message:'Invalid work schedule.'};}
 if(exposure.duration==='long'&&x.standardRestConfirmed!==true)return {status:'missing',reason:'Long-duration work requires confirmation of standard rest allowances.'};
 if(x.peakFrequency!==undefined&&(!positive(x.peakFrequency)||x.peakFrequency<x.frequency))return {status:'invalid',reason:'Active lifting rate cannot be below the sampled average.'};
 if(x.peakFrequency!==undefined&&x.peakFrequency>15)return {status:'excluded',reason:'Intermittent averaging is not applicable when the active lifting rate exceeds 15/min.'};
 const D=Math.abs(d.verticalCm!-o.verticalCm),FM=frequencyMultiplier(x.frequency,exposure.duration,o.verticalCm);
 const origin=endpoint(o,D,FM,x.loadKg,x.coupling);
 const destination=x.significantControl?endpoint(d as LiftEndpoint,D,FM,x.loadKg,x.coupling):undefined;
 const limiting=destination&&destination.RWL<origin.RWL?'destination':'origin';
 const chosen=limiting==='destination'?destination!:origin;
 const base={origin,destination,limiting,...exposure,frequency:x.frequency} as const;
 if(chosen.RWL===0)return {...base,status:'outside-limits',RWL:0,LI:null,reason:'At least one RNLE multiplier is zero. No positive recommended weight or finite lifting index; redesign/review the task.'};
 if(chosen.LI===null||!Number.isFinite(chosen.LI))return {status:'invalid',reason:'Calculated lifting index is not finite.'};
 return {...base,status:'ok',RWL:chosen.RWL,LI:chosen.LI};
}

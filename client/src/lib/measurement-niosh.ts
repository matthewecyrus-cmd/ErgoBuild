/** Revised NIOSH Lifting Equation (2021 Applications Manual), single-task only.
 * https://www.cdc.gov/niosh/media/pdfs/2026/06/94-110_2021-revision.pdf
 * Sections 1.3, 2.3, Tables 5 and 7. Do not use pose model scale as measured cm.
 * Caller supplies confirmed task variables; no guessed duration or coupling.
 */
type N = number|null|undefined;
export type RNLEDuration='short'|'moderate'|'long';
type Units='metric'|'us';
type Coupling='good'|'fair'|'poor';
type Location={horizontal:N;vertical:N;asymmetry:N};
export type RNLEInput={
 units:Units; load:N; frequency:N; duration:RNLEDuration|null;
 coupling:Coupling|null; applicabilityConfirmed:boolean|null;
 durationConfirmed:boolean|null; significantDestinationControl:boolean|null;
 origin:Location;destination:{vertical:N;horizontal?:N;asymmetry?:N};
};
const finite=(v:N):v is number=>typeof v==='number'&&Number.isFinite(v);
const F=[.2,.5,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15];
const FM=[
 [1,1,.95,.95,.85,.85],
 [.97,.97,.92,.92,.81,.81],
 [.94,.94,.88,.88,.75,.75],
 [.91,.91,.84,.84,.65,.65],
 [.88,.88,.79,.79,.55,.55],
 [.84,.84,.72,.72,.45,.45],
 [.80,.80,.60,.60,.35,.35],
 [.75,.75,.50,.50,.27,.27],
 [.70,.70,.42,.42,.22,.22],
 [.60,.60,.35,.35,.18,.18],
 [.52,.52,.30,.30,0,.15],
 [.45,.45,.26,.26,0,.13],
 [.41,.41,0,.23,0,0],
 [.37,.37,0,.21,0,0],
 [0,.34,0,0,0,0],
 [0,.31,0,0,0,0],
 [0,.28,0,0,0,0]
] as const;
export function rnleFrequencyMultiplier(frequency:N,duration:RNLEDuration|null,vertical:N,units:Units):number|null{
 if(!finite(frequency)||frequency<=0||!finite(vertical)||vertical<0||!['metric','us'].includes(units)||!duration||!['short','moderate','long'].includes(duration))return null;
 const col=2*['short','moderate','long'].indexOf(duration)+Number(vertical>=(units==='metric'?75:30));
 const f=Math.max(.2,frequency);
 if(f>15)return 0;
 const i=F.findIndex(x=>x>=f);
 if(F[i]===f||i===0)return FM[i][col];
 // Above the last supported frequency the manual specifies RWL=0.
 if(FM[i][col]===0)return 0;
 return FM[i-1][col]+(FM[i][col]-FM[i-1][col])*(f-F[i-1])/(F[i]-F[i-1]);
}
export function rnleCouplingMultiplier(coupling:Coupling|null,vertical:N,units:Units):number|null{
 if(!finite(vertical)||vertical<0||!['metric','us'].includes(units))return null;
 if(coupling==='good')return 1;
 if(coupling==='poor')return .9;
 if(coupling==='fair')return vertical>=(units==='metric'?75:30)?1:.95;
 return null;
}
type Multipliers={LC:number;HM:number;VM:number;DM:number;AM:number;FM:number;CM:number};
type PointResult={rwl:number;li:number|null;multipliers:Multipliers;zeroMultipliers:string[]};
type Result=
 | {status:'missing_or_invalid'|'not_applicable';reasons:string[];liftingIndex:null;recommendedWeightLimit:null}
 | {status:'computed'|'zero_rwl';liftingIndex:number|null;recommendedWeightLimit:number;limitingLocation:'origin'|'destination';origin:PointResult;destination:PointResult|null;units:Units};
export function calculateRNLE(input:RNLEInput):Result{
 const fail=(reasons:string[],status:'missing_or_invalid'|'not_applicable'='missing_or_invalid'):Result=>({status,reasons,liftingIndex:null,recommendedWeightLimit:null});
 if(input.applicabilityConfirmed===false)return fail(['RNLE single-task applicability not satisfied'],'not_applicable');
 const errors:string[]=[];
 if(input.applicabilityConfirmed!==true)errors.push('applicability not confirmed');
 if(input.durationConfirmed!==true)errors.push('duration/recovery classification not confirmed');
 if(!['metric','us'].includes(input.units))errors.push('units');
 if(!finite(input.load)||input.load<=0)errors.push('load');
 if(!finite(input.frequency)||input.frequency<=0)errors.push('frequency');
 if(!input.duration||!['short','moderate','long'].includes(input.duration))errors.push('duration');
 if(!input.coupling||!['good','fair','poor'].includes(input.coupling))errors.push('coupling');
 if(typeof input.significantDestinationControl!=='boolean')errors.push('destination control');
 const validate=(v:N,name:string,min=0,max=Infinity)=>{if(!finite(v)||v<min||v>max)errors.push(name);};
 validate(input.origin?.horizontal,'origin horizontal');
 validate(input.origin?.vertical,'origin vertical');
 validate(input.origin?.asymmetry,'origin asymmetry',-180,180);
 validate(input.destination?.vertical,'destination vertical');
 if(input.significantDestinationControl===true){
  validate(input.destination?.horizontal,'destination horizontal');
  validate(input.destination?.asymmetry,'destination asymmetry',-180,180);
 }
 if(errors.length)return fail(errors);
 const metric=input.units==='metric', lc=metric?23:51, minH=metric?25:10,maxH=metric?63:25, optV=metric?75:30,maxV=metric?175:70,minD=metric?25:10;
 const distance=Math.abs(input.destination.vertical!-input.origin.vertical!);
 const dm=distance>maxV?0:Math.min(1,.82+(metric?4.5:1.8)/Math.max(minD,distance));
 // Table 5 specifies the hand height at the origin for frequency; CM is location-specific.
 const point=(p:Location):PointResult=>{
  const h=p.horizontal!,v=p.vertical!,a=Math.abs(p.asymmetry!);
  const multipliers={LC:lc,HM:h>maxH?0:Math.min(1,minH/Math.max(minH,h)),VM:v>maxV?0:1-(metric?.003:.0075)*Math.abs(v-optV),DM:dm,AM:a>135?0:1-.0032*a,
   FM:rnleFrequencyMultiplier(input.frequency,input.duration,input.origin.vertical,input.units)!,CM:rnleCouplingMultiplier(input.coupling,v,input.units)!};
  const rwl=Object.values(multipliers).reduce((x,y)=>x*y,1);
  return {rwl,li:rwl>0?input.load!/rwl:null,multipliers,zeroMultipliers:Object.entries(multipliers).filter(([,v])=>v===0).map(([k])=>k)};
 };
 const origin=point(input.origin), destination=input.significantDestinationControl?point(input.destination as Location):null;
 const limitingLocation=destination&&destination.rwl<origin.rwl?'destination':'origin';
 const limiting=limitingLocation==='destination'?destination!:origin;
 return {status:limiting.rwl===0?'zero_rwl':'computed',liftingIndex:limiting.li,recommendedWeightLimit:limiting.rwl,limitingLocation,origin,destination,units:input.units};
}

import type {TaskProfile} from '@/lib/ergo-engine';
import type {WorksheetContext} from '@/lib/worksheet-adapter';
import type {ObservedPosture,RevisedStrainInputs} from '@/lib/worksheet-scoring';
type Props={profile:TaskProfile;onChange:(patch:Partial<TaskProfile>)=>void;allowStatic?:boolean};
const inputClass='w-full mt-1 rounded border border-input bg-background px-2 py-1.5 text-sm';
const numbers:[keyof WorksheetContext,string,number,number,number][]=[
 ['heldSecondsA','RULA arm/wrist posture hold (s)',0,86400,1],['heldSecondsB','RULA neck/trunk/legs hold (s)',0,86400,1],
 ['rulaRepetitionsA','RULA arm/wrist actions/min',0,600,.1],['rulaRepetitionsB','RULA neck/trunk actions/min',0,600,.1],
 ['heldSecondsREBA','REBA static posture hold (s)',0,86400,1],['rebaSmallRangeReps','REBA small-range actions/min (not walking)',0,600,.1],
 ['rulaForceA','RULA force score A override (0–3)',0,3,1],['rulaForceB','RULA force score B override (0–3)',0,3,1],
 ['rebaLoadForce','REBA force score override (0–3)',0,3,1],['rebaCoupling','REBA coupling score (0 good; 3 unacceptable)',0,3,1]
];
const postAngles:[keyof ObservedPosture,string,number,number][]=[
 ['upper','Upper-arm flexion (+) / extension (−)',-180,180],['elbow','Elbow flexion',0,180],['wrist','Wrist flexion (+) / extension (−)',-90,90],['neck','Neck flexion (+) / extension (−)',-90,90],['trunk','Trunk flexion (+) / extension (−)',-180,180],['knee','Knee flexion',0,180]
];
const postFlags:[keyof ObservedPosture,string][]=[
 ['shoulderRaised','Shoulder raised'],['armAbducted','Upper arm abducted'],['armRotated','Upper arm rotated'],['armSupported','Arm supported / leaning'],['gravityAssisted','Gravity-assisted arm'],['forearmAcrossOrOutside','Forearm across midline or out to side'],
 ['wristDeviated','Wrist deviation'],['wristTwisted','Wrist twisted (REBA)'],['wristEndRange','End-range forearm twist (RULA)'],
 ['neckTwisted','Neck twisted'],['neckSideBent','Neck side-bent'],['trunkTwisted','Trunk twisted'],['trunkSideBent','Trunk side-bent'],['seated','Seated'],['trunkSupported','Trunk well supported'],['legsBalanced','Feet/legs supported and balanced']
];
const rsiNumbers:[keyof RevisedStrainInputs,string,number,number,number][]=[
 ['intensity','Exertion intensity (0–1 MVC or Borg CR-10 ÷ 10)',.001,1,.01],['effortsPerMinute','Exertions per minute',.001,600,.1],['secondsPerEffort','Seconds per exertion',.001,86400,.1],['wristFlexion','Wrist flexion (+) / extension (−), degrees',-90,90,.1],['hoursPerDay','Daily task exposure (hours)',.001,24,.1]
];
function numeric(value:string,min:number,max:number,integer=false):number|undefined{
 if(value==='')return undefined;const n=Number(value);
 return Number.isFinite(n)&&n>=min&&n<=max&&(!integer||Number.isInteger(n))?n:undefined;
}
function Tri({value,onChange,label}:{value:boolean|undefined;onChange:(v:boolean|undefined)=>void;label:string}){
 return <label className="block">{label}<select className={inputClass} value={value===undefined?'':value?'yes':'no'} onChange={e=>onChange(e.target.value===''?undefined:e.target.value==='yes')}><option value="">Unknown / auto</option><option value="yes">Yes</option><option value="no">No</option></select></label>;
}
export function WorksheetInputs({profile,onChange,allowStatic=false}:Props){
 const w=profile.worksheet??{};
 const setW=(patch:Partial<WorksheetContext>)=>onChange({worksheet:{...w,...patch}});
 const setPost=(side:'left'|'right',patch:Partial<ObservedPosture>)=>setW({staticPosture:{...w.staticPosture,[side]:{...w.staticPosture?.[side],...patch}}});
 const rsi:NonNullable<TaskProfile['rsiInputs']>=profile.rsiInputs??{};
 return <div className="space-y-3 text-xs">
 <details className="border rounded-md p-3"><summary className="cursor-pointer font-semibold">RULA / REBA worksheet inputs</summary>
 <p className="my-2 text-muted-foreground">Confirm exposure variables independently. Blank = unverified; candidate scores remain provisional. Duration of the whole task is not the static posture hold time.</p>
 <div className="grid grid-cols-2 gap-2">
 {numbers.map(([key,label,min,max,step])=><label key={key}>{label}<input className={inputClass} type="number" min={min} max={max} step={step} value={typeof w[key]==='number'?String(w[key]):''} placeholder="Unknown" onChange={e=>setW({[key]:numeric(e.target.value,min,max,step===1&&max===3)})}/></label>)}
 <label>Load pattern<select className={inputClass} value={w.loadMode??''} onChange={e=>setW({loadMode:e.target.value===''?undefined:e.target.value==='intermittent'?'intermittent':'static-or-repeated'})}><option value="">Unknown</option><option value="intermittent">Intermittent</option><option value="static-or-repeated">Static or repeated</option></select></label>
 <Tri label="Shock / rapid buildup of force" value={w.shock} onChange={shock=>setW({shock})}/>
 <Tri label="Rapid large posture changes or unstable base" value={w.rapidOrUnstable} onChange={rapidOrUnstable=>setW({rapidOrUnstable})}/>
 </div>
 {allowStatic&&<div className="mt-3 space-y-3"><p className="text-muted-foreground">Optional observed posture overrides for the confirmed unchanging clip only. Enter each side independently.</p>{(['left','right'] as const).map(side=><details className="border rounded p-2" key={side}><summary className="cursor-pointer capitalize font-semibold">{side} posture inputs</summary><div className="grid grid-cols-2 gap-2 mt-2">{postAngles.map(([key,label,min,max])=><label key={key}>{label}<input className={inputClass} type="number" min={min} max={max} step=".1" placeholder="Auto" value={typeof w.staticPosture?.[side]?.[key]==='number'?String(w.staticPosture?.[side]?.[key]):''} onChange={e=>setPost(side,{[key]:numeric(e.target.value,min,max)})}/></label>)}{postFlags.map(([key,label])=><Tri key={key} label={label} value={typeof w.staticPosture?.[side]?.[key]==='boolean'?Boolean(w.staticPosture?.[side]?.[key]):undefined} onChange={v=>setPost(side,{[key]:v})}/>)}</div></details>)}</div>}
 </details>
 <details className="border rounded-md p-3"><summary className="cursor-pointer font-semibold">2017 Revised Strain Index — observed inputs</summary>
 <p className="my-2 text-muted-foreground">One hand per assessment. No estimate from object weight, whole-cycle duration or pose-only wrist bend. Missing or incompatible inputs return N/A.</p>
 <div className="grid grid-cols-2 gap-2">
 <label>Assessed hand<select className={inputClass} value={rsi.side??''} onChange={e=>onChange({rsiInputs:{...rsi,side:e.target.value==='left'?'left':e.target.value==='right'?'right':undefined}})}><option value="">Select hand</option><option value="left">Left</option><option value="right">Right</option></select></label>
 {rsiNumbers.map(([key,label,min,max,step])=><label key={key}>{label}<input className={inputClass} type="number" min={min} max={max} step={step} placeholder="Required" value={rsi[key]??''} onChange={e=>onChange({rsiInputs:{...rsi,[key]:numeric(e.target.value,min,max)}})}/></label>)}
 </div><button type="button" className="mt-2 underline text-muted-foreground" onClick={()=>onChange({rsiInputs:undefined})}>Clear RSI inputs</button>
 </details>
 </div>;
}

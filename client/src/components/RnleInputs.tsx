import type {TaskProfile} from '@/lib/ergo-engine';
import {calculateLift,RNLE_LIMITATIONS,type LiftDraft,type LiftEndpoint,type WorkPeriod} from '@/lib/rnle';
type Props={profile:TaskProfile;onChange:(patch:Partial<TaskProfile>)=>void};
const cls='w-full mt-1 rounded border border-input bg-background px-2 py-1.5 text-sm';
function Num({label,value,onChange,min=0,step=.1}:{label:string;value:number|undefined;onChange:(n:number|undefined)=>void;min?:number;step?:number}){
 return <label className="block">{label}<input className={cls} type="number" min={min} step={step} placeholder="Required" value={value??''} onChange={e=>onChange(e.target.value===''?undefined:Number(e.target.value))}/></label>;
}
export function RnleInputs({profile,onChange}:Props){
 const r:LiftDraft=profile.rnle??{};
 const set=(patch:LiftDraft)=>onChange({rnle:{...r,...patch}});
 const setPoint=(point:'origin'|'destination',patch:Partial<LiftEndpoint>)=>set({[point]:{...r[point],...patch}});
 const periods=r.periods??[];
 const setPeriod=(i:number,patch:Partial<WorkPeriod>)=>set({periods:periods.map((p,j)=>j===i?{...p,...patch}:p)});
 const preview=calculateLift(r);
 return <details className="border rounded-md p-3 text-xs" open={r.applicability==='confirmed'||undefined}>
 <summary className="cursor-pointer font-semibold">NIOSH lifting assessment (RNLE 2021)</summary>
 <p className="my-2 text-muted-foreground">Separate from generic task load and repetition settings. Enter actual measured values, not default or pose-estimated distances. Single-task lifting/lowering only.</p>
 <ul className="list-disc pl-4 space-y-1">{RNLE_LIMITATIONS.map(s=><li key={s}>{s}</li>)}</ul>
 <label className="block mt-3">Applicability — review all conditions above
 <select className={cls} value={r.applicability??''} onChange={e=>set({applicability:e.target.value==='confirmed'?'confirmed':e.target.value==='excluded'?'excluded':undefined})}>
 <option value="">Not assessed</option><option value="confirmed">All conditions confirmed</option><option value="excluded">One or more conditions excluded</option></select></label>
 {r.applicability==='confirmed'&&<div className="mt-3 space-y-3">
 <div className="grid grid-cols-2 gap-2">
 <Num label="Measured load (kg, including container)" value={r.loadKg} onChange={loadKg=>set({loadKg})}/>
 <label>Overall coupling<select className={cls} value={r.coupling??''} onChange={e=>set({coupling:e.target.value==='good'?'good':e.target.value==='fair'?'fair':e.target.value==='poor'?'poor':undefined})}><option value="">Select</option><option value="good">Good</option><option value="fair">Fair</option><option value="poor">Poor</option></select></label>
 </div>
 <p className="text-muted-foreground">Reach H: horizontal distance from midpoint of inner ankles to midpoint of hand grasps. Height V: floor to hands. Asymmetry A: load angle relative to neutral body midline, not torso rotation.</p>
 <div className="grid grid-cols-2 gap-2">
 <Num label="Origin H (cm)" value={r.origin?.horizontalCm} onChange={horizontalCm=>setPoint('origin',{horizontalCm})}/>
 <Num label="Origin V (cm)" value={r.origin?.verticalCm} onChange={verticalCm=>setPoint('origin',{verticalCm})}/>
 <Num label="Origin A (degrees)" min={-180} value={r.origin?.asymmetryDeg} onChange={asymmetryDeg=>setPoint('origin',{asymmetryDeg})}/>
 <Num label="Destination V (cm)" value={r.destination?.verticalCm} onChange={verticalCm=>setPoint('destination',{verticalCm})}/>
 </div>
 <label>Significant control at destination?<select className={cls} value={r.significantControl===undefined?'':r.significantControl?'yes':'no'} onChange={e=>set({significantControl:e.target.value===''?undefined:e.target.value==='yes'})}><option value="">Not assessed</option><option value="yes">Yes — hold, regrasp or guide/position load</option><option value="no">No</option></select></label>
 {r.significantControl&&<div className="grid grid-cols-2 gap-2">
 <Num label="Destination H (cm)" value={r.destination?.horizontalCm} onChange={horizontalCm=>setPoint('destination',{horizontalCm})}/>
 <Num label="Destination A (degrees)" min={-180} value={r.destination?.asymmetryDeg} onChange={asymmetryDeg=>setPoint('destination',{asymmetryDeg})}/>
 </div>}
 <div className="grid grid-cols-2 gap-2">
 <Num label="Observed average lifts/min (15-min sample)" value={r.frequency} onChange={frequency=>set({frequency})}/>
 <Num label="Active rate if intermittent (optional)" value={r.peakFrequency} onChange={peakFrequency=>set({peakFrequency})}/>
 </div>
 <p className="text-muted-foreground">For intermittent work, divide the observed lift count by 15. Only use intermittent averaging when the active rate is at most 15/min. Include short within-session pauses in session duration; do not count them as inter-session recovery.</p>
 <div className="border rounded p-2 space-y-2">
 <div className="font-semibold">Daily lifting work/recovery schedule</div>
 <p className="text-muted-foreground">Enter chronological work sessions for the full day. Recovery means light work or rest before the next lifting session, not other strenuous work. Do not enter video duration.</p>
 {periods.map((p,i)=><div key={i} className="grid grid-cols-2 gap-2 border-b pb-2">
 <Num label={`Session ${i+1}: work minutes`} value={Number.isFinite(p.workMinutes)?p.workMinutes:undefined} onChange={n=>setPeriod(i,{workMinutes:n??NaN})}/>
 <Num label="Following recovery (min)" value={p.recoveryMinutes} onChange={recoveryMinutes=>setPeriod(i,{recoveryMinutes})}/>
 <button type="button" className="underline text-muted-foreground text-left" onClick={()=>set({periods:periods.filter((_,j)=>i!==j)})}>Remove session</button>
 </div>)}
 <button type="button" className="underline font-medium" onClick={()=>set({periods:[...periods,{workMinutes:NaN}]})}>+ Add work session</button>
 </div>
 <label className="flex gap-2 items-center"><input type="checkbox" checked={r.standardRestConfirmed===true} onChange={e=>set({standardRestConfirmed:e.target.checked})}/> Standard industrial rest allowances confirmed (required for long-duration category)</label>
 </div>}
 <div className="mt-3 border-t pt-2">
 {preview.status==='ok'?<div><strong>LI {preview.LI.toFixed(2)}</strong> · RWL {preview.RWL.toFixed(2)} kg · {preview.duration} · limiting {preview.limiting}<p>Origin LI {preview.origin.LI?.toFixed(2)}{preview.destination&&` / Destination LI ${preview.destination.LI?.toFixed(2)}`}</p><p>NIOSH recommends LI ≤ 1.0; this does not guarantee safety.</p></div>:<p>{preview.reason}</p>}
 <button type="button" className="mt-2 underline text-muted-foreground" onClick={()=>onChange({rnle:undefined})}>Clear RNLE inputs</button></div>
 </details>;
}

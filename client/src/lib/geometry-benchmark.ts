/** Dataset-independent geometry benchmarking, no inference or network access.
 * Ground truth must be independently obtained, with compatible conventions.
 * Missing estimates are counted in coverage, not silently excluded from totals.
 */
import {measureSegments,type SegmentAngles,type V,type Estimate} from './segment-kinematics';
import type {Point} from './joint-evidence';
export const ANGLES=['trunkPitch','trunkSide','trunkTwist','headPitch','headPitchVertical','headSide','headTwist','leftUpper','rightUpper','leftAbduction','rightAbduction','leftElbow','rightElbow','leftKnee','rightKnee','leftThigh','rightThigh','leftElevation','rightElevation'] as const;
export type AngleKey=typeof ANGLES[number];
export interface ReferenceFrame{
 id:string;
 /** Group labels e.g. subject, camera view, PPE, posture; no identifying data. */
 group:string;
 landmarks:Point[];
 /** Measured camera gravity vector, in same coordinates as landmarks. */
 gravityUp?:V;
 expected:Partial<Record<AngleKey,number>>;
}
export interface Metric{
 angle:AngleKey;references:number;estimated:number;review:number;missing:number;coverage:number;
 mae:number|null;rmse:number|null;bias:number|null;p90:number|null;within10:number|null;
}
export interface BenchmarkInput{
 schema:'ergokit-segment-reference-v1';
 /** Distinguish synthetic coordinates, motion-capture landmarks, and CV output. */
 provenance:'synthetic'|'mocap-landmarks'|'cv-vs-independent-reference';
 frames:ReferenceFrame[];
}
const finite=(n:unknown):n is number=>typeof n==='number'&&Number.isFinite(n);
const circular=new Set<AngleKey>(['trunkPitch','trunkTwist','headTwist','leftUpper','rightUpper','leftThigh','rightThigh']);
function error(k:AngleKey,a:number,b:number){
 const d=a-b;
 return circular.has(k)?((d+180)%360+360)%360-180:d;
}
function metric(k:AngleKey,rows:{actual:Estimate|undefined;reference:number}[]):Metric{
 const errors=rows.flatMap(r=>r.actual&&finite(r.actual.degrees)?[error(k,r.actual.degrees,r.reference)]:[]);
 const n=errors.length,m=rows.length,abs=errors.map(Math.abs).sort((a,b)=>a-b);
 const avg=(values:number[])=>values.reduce((s,x)=>s+x,0)/values.length;
 return {angle:k,references:m,estimated:n,review:rows.filter(r=>r.actual?.review).length,missing:m-n,coverage:n/m,
 mae:n?avg(abs):null,rmse:n?Math.sqrt(avg(errors.map(e=>e*e))):null,bias:n?avg(errors):null,
 p90:n?abs[Math.ceil(.9*n)-1]:null,within10:n?abs.filter(e=>e<=10).length/n:null};
}
function validate(data:BenchmarkInput){
 if(data?.schema!=='ergokit-segment-reference-v1'||!['synthetic','mocap-landmarks','cv-vs-independent-reference'].includes(data.provenance)||!Array.isArray(data.frames)||!data.frames.length)throw Error('Invalid benchmark schema/provenance/frames');
 const ids=new Set<string>();
 for(const f of data.frames){
  if(!f||typeof f.id!=='string'||!f.id||ids.has(f.id)||typeof f.group!=='string'||!f.group||!Array.isArray(f.landmarks)||f.landmarks.length!==33||!f.expected||typeof f.expected!=='object'||Array.isArray(f.expected))throw Error('Invalid or duplicate frame');
  ids.add(f.id);
  for(const p of f.landmarks)if(!p||![p.x,p.y,p.z,p.visibility].every(finite)||p.visibility!<0||p.visibility!>1)throw Error('Invalid landmark in '+f.id+'; encode missing landmarks with visibility 0');
  if(f.gravityUp&&(![f.gravityUp.x,f.gravityUp.y,f.gravityUp.z].every(finite)||Math.hypot(f.gravityUp.x,f.gravityUp.y,f.gravityUp.z)<1e-6))throw Error('Invalid gravity vector in '+f.id);
  for(const [k,v] of Object.entries(f.expected))if(!ANGLES.includes(k as AngleKey)||!finite(v)||Math.abs(v)>180)throw Error('Unknown or invalid reference angle in '+f.id+': '+k);
  if(!Object.keys(f.expected).length)throw Error('Missing reference measurements in '+f.id);
 }
}
export function benchmarkGeometry(data:BenchmarkInput){
 validate(data);
 const evaluated=data.frames.map(f=>({frame:f,angles:measureSegments(f.landmarks,f.gravityUp)}));
 const summarize=(items:typeof evaluated)=>ANGLES.flatMap(k=>{
  const rows=items.flatMap(({frame,angles})=>finite(frame.expected[k])?[{actual:angles[k] as Estimate|undefined,reference:frame.expected[k]!}]:[]);
  return rows.length?[metric(k,rows)]:[];
 });
 const groups=Array.from(new Set(data.frames.map(f=>f.group))).map(group=>({group,metrics:summarize(evaluated.filter(x=>x.frame.group===group))}));
 return {schema:data.schema,provenance:data.provenance,frames:data.frames.length,metrics:summarize(evaluated),groups,
 warning:'Geometry-only benchmark; CV inference is not run here. Error metrics are conditional on available estimates. Coverage and review rates must be interpreted together with error.'};
}

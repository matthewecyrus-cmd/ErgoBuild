/** Session-local segment-length consistency checks for metric pose estimates.
 * The reference is a robust median of observed model lengths, NOT measured
 * anthropometry. No population-size or bilateral symmetry assumptions.
 * Calibrated length does not establish positional/angle accuracy.
 */
import type {Point} from './joint-evidence';
import type {V} from './segment-kinematics';
export const EDGES={
 leftUpper:[11,13],rightUpper:[12,14],leftForearm:[13,15],rightForearm:[14,16],
 leftThigh:[23,25],rightThigh:[24,26],leftShank:[25,27],rightShank:[26,28],
 shoulders:[11,12],hips:[23,24]
} as const;
export type Edge=keyof typeof EDGES;
const KEYS=Object.keys(EDGES) as Edge[];
const LIMBS=['leftUpper','rightUpper','leftForearm','rightForearm','leftThigh','rightThigh','leftShank','rightShank'] as const;
export const QUALITY_CONFIG={minVisibility:.8,minSamples:9,maxSamples:24,minSpacingMs:250,maxWindowMs:10000,maxRelativeMad:.08,reviewDeviation:.20,severeDeviation:.40,projectionLimit:.15,maxDisplacement:.06} as const;
export type LengthReference={meters:number;samples:number;relativeMad:number};
export type CalibrationProfile=Partial<Record<Edge,LengthReference>>;
export type EdgeCheck={status:'collecting'|'unavailable'|'unstable'|'consistent'|'review'|'severe';length?:number;reference?:number;relativeDeviation?:number};
export interface SkeletalQuality{
 phase:'collecting'|'ready'|'partial'|'unavailable';
 references:CalibrationProfile;
 edges:Record<Edge,EdgeCheck>;
 flagged:Edge[];
 severe:Edge[];
 elapsedMs:number;
}
const finite=(p:Point|undefined):p is Point=>!!p&&[p.x,p.y,p.z,p.visibility].every(Number.isFinite);
const distance=(a:V,b:V)=>Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z);
const median=(xs:number[])=>{const a=xs.slice().sort((x,y)=>x-y);return (a[Math.floor((a.length-1)/2)]+a[Math.ceil((a.length-1)/2)])/2;};
function length(p:Point[],edge:Edge,image?:Point[]){
 const [a,b]=EDGES[edge],x=p[a],y=p[b];
 if(!finite(x)||!finite(y)||Math.min(x.visibility!,y.visibility!)<QUALITY_CONFIG.minVisibility)return;
 if(image&&(!finite(image[a])||!finite(image[b])||Math.min(image[a].visibility!,image[b].visibility!)<QUALITY_CONFIG.minVisibility))return;
 const d=distance(x,y);
 return Number.isFinite(d)&&d>=.035&&d<=1.2?d:undefined;
}
export class SegmentCalibration{
 private start?:number;
 private lastTime?:number;
 private lastSample?:number;
 private values:Partial<Record<Edge,number[]>>={};
 private refs:CalibrationProfile={};
 private closed=false;
 reset(){this.start=undefined;this.lastTime=undefined;this.lastSample=undefined;this.values={};this.refs={};this.closed=false;}
 /** One subject and one capture session per instance. No future-frame leakage. */
 observe(p:Point[],timestampMs:number,image?:Point[]):SkeletalQuality{
  if(!Number.isFinite(timestampMs))throw new RangeError('Invalid calibration timestamp');
  if(this.lastTime!==undefined&&timestampMs<this.lastTime)this.reset();
  this.lastTime=timestampMs;
  if(this.start===undefined)this.start=timestampMs;
  const elapsedMs=timestampMs-this.start;
  if(elapsedMs>QUALITY_CONFIG.maxWindowMs)this.closed=true;
  const sample=!this.closed&&(this.lastSample===undefined||timestampMs-this.lastSample>=QUALITY_CONFIG.minSpacingMs);
  const edges={} as Record<Edge,EdgeCheck>;
  if(sample){
   this.lastSample=timestampMs;
   for(const k of KEYS){
    if(this.refs[k])continue;
    const d=length(p,k,image);
    if(d===undefined)continue;
    const xs=this.values[k]??(this.values[k]=[]);
    if(xs.length>=QUALITY_CONFIG.maxSamples)continue;
    xs.push(d);
    if(xs.length>=QUALITY_CONFIG.minSamples){
     const m=median(xs),mad=median(xs.map(v=>Math.abs(v-m)))/m;
     // Require at least 80% of observations within 15% of the median.
     const inliers=xs.filter(v=>Math.abs(v-m)/m<=.15).length/xs.length;
     if(mad<=QUALITY_CONFIG.maxRelativeMad&&inliers>=.8)this.refs[k]={meters:m,samples:xs.length,relativeMad:mad};
    }
   }
  }
  if(KEYS.every(k=>!!this.refs[k]||(this.values[k]?.length??0)>=QUALITY_CONFIG.maxSamples))this.closed=true;
  for(const k of KEYS){
   const d=length(p,k,image),r=this.refs[k],n=this.values[k]?.length??0;
   if(d===undefined){edges[k]={status:'unavailable',reference:r?.meters};continue;}
   if(!r){edges[k]={status:this.closed||n>=QUALITY_CONFIG.maxSamples?'unstable':'collecting',length:d};continue;}
   const relativeDeviation=Math.abs(d-r.meters)/r.meters;
   edges[k]={status:relativeDeviation>=QUALITY_CONFIG.severeDeviation?'severe':relativeDeviation>=QUALITY_CONFIG.reviewDeviation?'review':'consistent',length:d,reference:r.meters,relativeDeviation};
  }
  const n=KEYS.filter(k=>!!this.refs[k]).length;
  return {phase:n===KEYS.length?'ready':!this.closed?'collecting':n?'partial':'unavailable',
   references:Object.fromEntries(KEYS.flatMap(k=>this.refs[k]?[[k,{...this.refs[k]}]]:[])) as CalibrationProfile,
   edges,flagged:KEYS.filter(k=>edges[k].status!=='consistent'),severe:KEYS.filter(k=>edges[k].status==='severe'),elapsedMs};
 }
}
/** A diagnostic reconstruction, NOT a scoring input. Fix proximal anchor
 * and preserve raw segment directions. Only operate on fully observed,
 * stable chains within bounded correction and displacement limits.
 * This cannot repair orientation error or infer an occluded joint.
 */
export function projectStableLimbs(p:Point[],q:SkeletalQuality){
 const points=p.map(x=>({...x})),applied:Edge[]=[];
 const chains=[['leftUpper','leftForearm'],['rightUpper','rightForearm'],['leftThigh','leftShank'],['rightThigh','rightShank']] as const;
 for(const [first,second] of chains){
  const a=q.edges[first],b=q.edges[second];
  if(![a,b].every(x=>x.status==='consistent'&&x.reference!==undefined&&x.length!==undefined&&x.relativeDeviation!==undefined&&x.relativeDeviation<=QUALITY_CONFIG.projectionLimit))continue;
  const [root,middle]=EDGES[first],tip=EDGES[second][1];
  const move=(from:Point,to:Point,anchor:Point,scale:number)=>({...to,x:anchor.x+(to.x-from.x)*scale,y:anchor.y+(to.y-from.y)*scale,z:anchor.z+(to.z-from.z)*scale});
  const m=move(p[root],p[middle],p[root],a.reference!/a.length!);
  const t=move(p[middle],p[tip],m,b.reference!/b.length!);
  if(distance(m,p[middle])>QUALITY_CONFIG.maxDisplacement||distance(t,p[tip])>QUALITY_CONFIG.maxDisplacement)continue;
  points[middle]=m;points[tip]=t;applied.push(first,second);
 }
 return {points,applied,maximumDisplacement:Math.max(0,...points.map((x,i)=>distance(x,p[i])))};
}
export const JOINT_DEPENDENCIES:Record<string,Edge[]>={
 trunkFlexion:['shoulders','hips'],trunkLateral:['shoulders','hips'],trunkRotation:['shoulders','hips'],
 neckFlexion:['shoulders','hips'],neckLateral:['shoulders','hips'],headTwist:['shoulders','hips'],
 leftUpperArm:['leftUpper','shoulders','hips'],rightUpperArm:['rightUpper','shoulders','hips'],
 leftShoulderAbduction:['leftUpper','shoulders','hips'],rightShoulderAbduction:['rightUpper','shoulders','hips'],
 leftLowerArm:['leftUpper','leftForearm'],rightLowerArm:['rightUpper','rightForearm'],
 leftWrist:['leftForearm'],rightWrist:['rightForearm'],
 leftKnee:['leftThigh','leftShank'],rightKnee:['rightThigh','rightShank'],
 hipFlexion:['leftThigh','rightThigh','hips','shoulders']
};
export function skeletalReviewReason(q:SkeletalQuality,key:string):string|undefined{
 const bad=(JOINT_DEPENDENCIES[key]??[]).filter(k=>q.edges[k].status!=='consistent');
 if(!bad.length)return;
 return 'Segment-length QA: '+bad.map(k=>k+' '+q.edges[k].status).join(', ')+'. Model-derived reference, not anatomical calibration.';
}

/** Analytic two-link inverse-kinematics diagnostic. Fix measured root and tip,
 * enforce both reference lengths, choose the nearest feasible middle joint.
 * With noisy or occluded input there is no uniquely correct bend plane; refuse
 * ambiguous, infeasible or excessive-displacement fits. No scoring use.
 */
export function fitObservedLimbs(p:Point[],q:SkeletalQuality){
 const points=p.map(x=>({...x})),applied:Edge[]=[];
 const chains=[['leftUpper','leftForearm'],['rightUpper','rightForearm'],['leftThigh','leftShank'],['rightThigh','rightShank']] as const;
 const plus=(a:V,b:V):V=>({x:a.x+b.x,y:a.y+b.y,z:a.z+b.z});
 const minus=(a:V,b:V):V=>({x:a.x-b.x,y:a.y-b.y,z:a.z-b.z});
 const mul=(a:V,k:number):V=>({x:a.x*k,y:a.y*k,z:a.z*k});
 const dot=(a:V,b:V)=>a.x*b.x+a.y*b.y+a.z*b.z;
 const mag=(a:V)=>Math.hypot(a.x,a.y,a.z);
 for(const [first,second] of chains){
  const a=q.edges[first],b=q.edges[second];
  if(![a,b].every(x=>(x.status==='consistent'||x.status==='review')&&x.reference!==undefined&&x.relativeDeviation!==undefined&&x.relativeDeviation<=.30))continue;
  const [root,middle]=EDGES[first],tip=EDGES[second][1];
  const v=minus(p[tip],p[root]),d=mag(v),l1=a.reference!,l2=b.reference!;
  if(d<.03||d>l1+l2+1e-8||d<Math.abs(l1-l2)-1e-8)continue;
  const u=mul(v,1/d);
  const axial=(l1*l1-l2*l2+d*d)/(2*d),radius=Math.sqrt(Math.max(0,l1*l1-axial*axial));
  const center=plus(p[root],mul(u,axial));
  const relative=minus(p[middle],center),radial=minus(relative,mul(u,dot(relative,u))),r=mag(radial);
  if(radius>.002&&r<.01)continue;
  const fitted=radius<=.002?center:plus(center,mul(radial,radius/r));
  if(distance(fitted,p[middle])>QUALITY_CONFIG.maxDisplacement)continue;
  if(Math.abs(distance(fitted,p[root])-l1)>1e-5||Math.abs(distance(fitted,p[tip])-l2)>1e-5)continue;
  points[middle]={...p[middle],...fitted};applied.push(first,second);
 }
 return {points,applied,maximumDisplacement:Math.max(0,...points.map((x,i)=>distance(x,p[i])))};
}

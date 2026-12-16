/** Experimental confidence-anchored skeletal solver. References are measured
 * model-derived within the same capture, never population averages or mocap labels.
 * Missing landmarks remain missing. No hard anatomical angle clamps. */
import type {Landmark} from './interface';
export const EDGES=[[11,13],[13,15],[12,14],[14,16],[23,25],[25,27],[24,26],[26,28],[11,12],[23,24],[11,23],[12,24]] as const;
export type BoneReference={a:number;b:number;length:number;samples:number;relativeMad:number};
export const valid=(p:Landmark|undefined,min=.35):p is Landmark=>!!p&&[p.x,p.y,p.z,p.visibility].every(Number.isFinite)&&p.visibility>=min;
export const distance=(a:Landmark,b:Landmark)=>Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z);
const median=(a:number[])=>{const s=a.slice().sort((x,y)=>x-y);return (s[Math.floor((s.length-1)/2)]+s[Math.ceil((s.length-1)/2)])/2;};
export function estimateBoneReferences(frames:Landmark[][]):BoneReference[]{
 const refs:BoneReference[]=[];
 for(const [a,b] of EDGES){
  const lengths=frames.flatMap(p=>valid(p[a],.65)&&valid(p[b],.65)?[distance(p[a],p[b])]:[]).filter(d=>d>.04&&d<1.2);
  if(lengths.length<4)continue;
  const m=median(lengths),mad=median(lengths.map(d=>Math.abs(d-m)))/m;
  if(mad>.15||lengths.filter(d=>Math.abs(d-m)/m<=.25).length/lengths.length<.75)continue;
  refs.push({a,b,length:m,samples:lengths.length,relativeMad:mad});
 }
 return refs;
}
/** 0° is straight, 90° is perpendicular; no supplementary-angle confusion. */
export function flexionDegrees(a:Landmark,b:Landmark,c:Landmark):number|undefined{
 if(![a,b,c].every(p=>valid(p)))return;
 const u=[b.x-a.x,b.y-a.y,b.z-a.z],v=[c.x-b.x,c.y-b.y,c.z-b.z];
 const n=Math.hypot(...u)*Math.hypot(...v);if(n<1e-8)return;
 return Math.acos(Math.max(-1,Math.min(1,u.reduce((s,x,i)=>s+x*v[i],0)/n)))*180/Math.PI;
}
export function refineSkeleton(raw:Landmark[],refs:BoneReference[],iterations=16,maxMove=.08){
 const p=raw.map(x=>({...x}));
 const usable=refs.filter(r=>valid(raw[r.a])&&valid(raw[r.b])&&Number.isFinite(r.length)&&r.length>.04&&r.length<1.2);
 const energy=(v:Landmark[])=>usable.reduce((s,r)=>s+(distance(v[r.a],v[r.b])-r.length)**2,0);
 const before=energy(raw);
 if(!usable.length)return {points:p,before,after:before,applied:false,maxDisplacement:0};
 const axes=['x','y','z'] as const;
 // Iterative soft distance projections, distributed by relative uncertainty.
 // Restore towards observed points after each sweep; bounded displacements.
 for(let k=0;k<iterations;k++){
  for(const r of usable){
   const a=p[r.a],b=p[r.b],d=distance(a,b);if(d<1e-6)continue;
   const wa=1.05-raw[r.a].visibility,wb=1.05-raw[r.b].visibility;
   const delta=.35*(d-r.length)/d;
   for(const axis of axes){
    const q=(b[axis]-a[axis])*delta;
    a[axis]+=q*wa/(wa+wb);b[axis]-=q*wb/(wa+wb);
   }
  }
  for(let j=0;j<p.length;j++){
   if(!valid(raw[j]))continue;
   const weight=.12+.23*raw[j].visibility;
   for(const a of axes)p[j][a]+=(raw[j][a]-p[j][a])*weight;
   const d=distance(raw[j],p[j]);
   if(d>maxMove)for(const a of axes)p[j][a]=raw[j][a]+(p[j][a]-raw[j][a])*maxMove/d;
  }
 }
 const after=energy(p);
 if(!Number.isFinite(after)||after>=before-1e-12)return {points:raw.map(x=>({...x})),before,after:before,applied:false,maxDisplacement:0};
 const maxDisplacement=Math.max(0,...p.flatMap((v,i)=>valid(v)&&valid(raw[i])?[distance(v,raw[i])]:[]));
 return {points:p,before,after,applied:true,maxDisplacement};
}

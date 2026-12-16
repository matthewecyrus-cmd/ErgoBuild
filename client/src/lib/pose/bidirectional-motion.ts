/** Experimental offline directional-ensemble measurement, never production scoring.
 * Confidence is a visibility proxy, not calibrated uncertainty. */
import {ANGLE_KEYS,type Angles} from './motion-reconstruction';
export type Observations=Record<string,{degrees:number;visibility:number}>;
export type Fused={angles:Angles;count:Angles;disagreement:Angles};
const wrap=(x:number)=>((x+180)%360+360)%360-180;
const unsigned=(k:string)=>/(Elbow|Knee|Elevation)$/.test(k);
const diff=(a:number,b:number,k:string)=>unsigned(k)?a-b:wrap(a-b);
export function fuseDirectional(passes:Observations[]):Fused{
 const out:Fused={angles:{},count:{},disagreement:{}};
 for(const k of ANGLE_KEYS){
  const valid=passes.flatMap(p=>{const q=p[k];return q&&Number.isFinite(q.degrees)&&Number.isFinite(q.visibility)&&q.visibility>=.35?[{v:q.degrees,w:Math.min(1,q.visibility)}]:[]});
  if(!valid.length)continue;
  // Weighted medoid prevents averaging inconsistent pose hypotheses.
  const cost=(v:number)=>valid.reduce((s,p)=>s+p.w*Math.abs(diff(p.v,v,k)),0);
  const seed=valid.reduce((a,b)=>cost(b.v)<cost(a.v)?b:a);
  const inliers=valid.filter(p=>Math.abs(diff(p.v,seed.v,k))<=25);
  const delta=inliers.reduce((s,p)=>s+p.w*diff(p.v,seed.v,k),0)/inliers.reduce((s,p)=>s+p.w,0);
  const v=seed.v+delta;
  out.angles[k]=unsigned(k)?Math.max(0,Math.min(180,v)):wrap(v);
  out.count[k]=inliers.length;
  out.disagreement[k]=Math.max(...valid.flatMap(p=>valid.map(q=>Math.abs(diff(p.v,q.v,k)))));
 }
 return out;
}
/** Periodic anchors at 2 Hz, plus evidence-triggered anchors at >=0.3 s
 * intervals. Preserve all original 1 Hz anchor locations for ablation. */
export function shouldAnchor(i:number,last:number,length:number,f:Fused):boolean{
 if(i===0||i===length-1||i%5===0)return true;
 if(i-last<3)return false;
 return ANGLE_KEYS.some(k=>f.angles[k]===undefined||(f.disagreement[k]??0)>25);
}

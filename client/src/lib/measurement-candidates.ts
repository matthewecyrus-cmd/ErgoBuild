/** Experimental alternatives, evaluated only against disjoint COMFI subjects.
 * No candidate in this module is activated for workplace scoring.
 */
import type {Point} from './joint-evidence';
import {measureSegments,measure2DLimbAngles,type SegmentAngles,type Estimate} from './segment-kinematics';
import {normalizeMediaPipeWorld} from './ergo-engine';
import {calibrateSegments,type PoseModel} from './landmark-calibration';
const CORE=['trunkPitch','trunkSide','leftUpper','rightUpper','leftElevation','rightElevation','leftElbow','rightElbow','leftKnee','rightKnee'] as const;
type Key=typeof CORE[number];
const angleMap=(s:SegmentAngles)=>Object.fromEntries(CORE.flatMap(k=>s[k]&&Number.isFinite(s[k]!.degrees)?[[k,s[k]!.degrees]]:[]));
export function imageMetric(raw:Point[],world:Point[],aspect:number,depth:'image'|'world'):Point[]|undefined{
 if(raw.length!==33||world.length!==33||!Number.isFinite(aspect)||aspect<=0)return;
 const pairs=[[11,12],[23,24],[11,23],[12,24],[11,13],[12,14],[23,25],[24,26]];
 const ratios=pairs.flatMap(([a,b])=>{
  const q=[raw[a],raw[b],world[a],world[b]];
  if(q.some(p=>!p||!Number.isFinite(p.visibility)||(p.visibility??0)<.65||![p.x,p.y,p.z].every(Number.isFinite)))return [];
  const im=Math.hypot(raw[a].x-raw[b].x,(raw[a].y-raw[b].y)/aspect);
  const w=Math.hypot(world[a].x-world[b].x,world[a].y-world[b].y);
  return im>.015&&w>.035?[w/im]:[];
 }).sort((a,b)=>a-b);
 if(ratios.length<3)return;
 const scale=(ratios[Math.floor((ratios.length-1)/2)]+ratios[Math.floor(ratios.length/2)])/2;
 if(scale<=0||!Number.isFinite(scale))return;
 const ox=(raw[23].x+raw[24].x)/2,oy=(raw[23].y+raw[24].y)/2,oz=(raw[23].z+raw[24].z)/2,wz=(world[23].z+world[24].z)/2;
 return raw.map((p,i)=>({x:(p.x-ox)*scale,y:(p.y-oy)*scale/aspect,z:depth==='image'?(p.z-oz)*scale:world[i].z-wz,visibility:Math.min(p.visibility??0,world[i].visibility??0)}));
}
function circularMean(a:number,b:number,w:number):number{
 const d=((b-a+180)%360+360)%360-180;
 return ((a+(1-w)*d+180)%360+360)%360-180;
}
export function combine(full:SegmentAngles,heavy:SegmentAngles,mode:'preferred'|'weighted'|'agreement'):SegmentAngles{
 const out:SegmentAngles={};
 for(const k of CORE){
  const a=full[k],b=heavy[k];
  if(!a&&!b)continue;
  if(mode==='agreement'&&(!a||!b||Math.abs(((a.degrees-b.degrees+180)%360+360)%360-180)>15))continue;
  if(!a||!b){out[k]={...(a??b)!,review:true,reason:'Only one model available; candidate'};continue;}
  if(mode==='preferred'){
   const preferHeavy=k.endsWith('Elbow')||k==='trunkPitch';
   out[k]={...(preferHeavy?b:a),review:true,reason:'Predeclared development-model preference; candidate'};
  }else{
   const w=(a.visibility+.01)/(a.visibility+b.visibility+.02);
   const d=circularMean(a.degrees,b.degrees,w);
   out[k]={degrees:k.endsWith('Elbow')||k.endsWith('Knee')||k.endsWith('Elevation')?Math.abs(d):d,visibility:Math.min(a.visibility,b.visibility),review:true,reason:'Experimental ensemble; disagreement is not calibrated uncertainty'};
  }
 }
 return out;
}
export function alternatives(raw:Point[],world:Point[],aspect:number,model:PoseModel){
 const base=measureSegments(normalizeMediaPipeWorld(world.map(p=>({...p,visibility:p.visibility??0}))));
 const image=imageMetric(raw,world,aspect,'image'),hybrid=imageMetric(raw,world,aspect,'world');
 const planar=raw.map(p=>({...p,y:p.y/aspect}));
 return {base,calibrated:calibrateSegments(base,model),image:image?measureSegments(normalizeMediaPipeWorld(image.map(p=>({...p,visibility:p.visibility??0})))):{},hybrid:hybrid?measureSegments(normalizeMediaPipeWorld(hybrid.map(p=>({...p,visibility:p.visibility??0})))):{},planar:measure2DLimbAngles(planar)};
}
export function flatten(s:SegmentAngles){return angleMap(s);}

/** Experimental residual model runtime. Deliberately separate from workplace
 * scoring: an experimental bundle can only be evaluated through this API,
 * never silently applied to the production engine. */
export const LEARNED_SOURCES=['rtmw3d_posecrop_pinhole','full_base','heavy_base','rtmw3d_posecrop_prior','rtmw3d_posecrop_ik','full_planar','heavy_planar'] as const;
export type Mode='affine'|'multimodel';
export type Candidates=Record<string,Record<string,number>>;
export interface ExperimentalBundle {schema:1;status:'experimental-development-only';subjects:string[];sources:string[];models:Record<Mode,Record<string,number[]>>}
const wrap=(x:number)=>((x+180)%360+360)%360-180;
export function correctionFeatures(c:Candidates,key:string,mode:Mode){
 const vals=LEARNED_SOURCES.map(n=>c[n]?.[key]).map(v=>Number.isFinite(v)?v:undefined);
 const anchor=vals.slice(0,3).find(v=>v!==undefined);
 if(anchor===undefined)return;
 const x=anchor/90,f=[1,x];
 if(mode==='multimodel'){
  f.push(x*Math.abs(x),Math.sin(anchor*Math.PI/180),Math.cos(anchor*Math.PI/180));
  for(const v of vals)f.push(v===undefined?0:wrap(v-anchor)/90,v===undefined?0:1);
 }
 return {anchor,features:f};
}
export function evaluateExperimentalCorrection(bundle:ExperimentalBundle,c:Candidates,key:string,mode:Mode):number|undefined{
 if(bundle.schema!==1||bundle.status!=='experimental-development-only'||bundle.sources.join('|')!==LEARNED_SOURCES.join('|'))throw Error('Unsupported experimental model schema');
 const x=correctionFeatures(c,key,mode),w=bundle.models[mode]?.[key];
 if(!x||!w)return;
 if(w.length!==x.features.length||w.some(v=>!Number.isFinite(v)))throw Error('Invalid coefficient vector');
 const delta=Math.max(-60,Math.min(60,w.reduce((s,v,i)=>s+v*x.features[i],0)));
 const y=x.anchor+delta;
 return /(?:Elbow|Knee|Elevation)$/.test(key)?Math.max(0,Math.min(180,y)):wrap(y);
}

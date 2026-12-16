/** Angle-level fusion avoids averaging incompatible camera-space coordinates.
 * Both inputs must share the same angle definitions and units.
 * Equal weights are a predeclared development hypothesis, not learned accuracy. */
import type {Estimate,SegmentAngles} from '../segment-kinematics';
const KEYS=['trunkPitch','trunkSide','leftUpper','rightUpper','leftElevation','rightElevation','leftElbow','rightElbow','leftKnee','rightKnee'] as const;
export function fuseAngles(a:SegmentAngles,b:SegmentAngles,mode:'mean'|'rtm-first'):SegmentAngles{
 const out:SegmentAngles={};
 const ok=(x:Estimate|undefined):x is Estimate=>!!x&&Number.isFinite(x.degrees)&&Number.isFinite(x.visibility)&&x.visibility>=.35;
 for(const k of KEYS){
  const x=a[k],y=b[k];
  if(!ok(x)&&!ok(y))continue;
  if(!ok(x)||!ok(y)){out[k]={...(ok(y)?y:x!),review:true,reason:'Single backend available; experimental'};continue;}
  const delta=((y.degrees-x.degrees+180)%360+360)%360-180;
  const mean=((x.degrees+delta/2+180)%360+360)%360-180;
  out[k]={degrees:mode==='rtm-first'?y.degrees:mean,visibility:Math.min(x.visibility,y.visibility),review:true,reason:'Experimental fusion; model disagreement '+Math.abs(delta).toFixed(1)+' degrees'};
 }
 return out;
}

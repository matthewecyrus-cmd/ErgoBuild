/** Experimental pose backend contract. Camera-space right/down/away, metres.
 * Model confidence is a proxy, not calibrated MediaPipe visibility.
 * Missing points are NaN with zero confidence; never use for scoring. */
export interface Landmark { x:number; y:number; z:number; visibility:number }
export interface PoseFrame { landmarks:Landmark[]; timestampMs:number; source:string; confidence:number }
export interface PoseBackend {
 name:string; init():Promise<void>;
 processFrame(image:HTMLCanvasElement,timestampMs:number):Promise<PoseFrame|null>;
 close():Promise<void>;
}
export type Point3 = readonly [number,number,number];
export function mapRtmw3dToMediaPipeStyle(points:readonly Point3[],scores:readonly number[]):Landmark[] {
 const out:Landmark[]=Array.from({length:33},()=>({x:NaN,y:NaN,z:NaN,visibility:0}));
 const map:Record<number,number>={0:0,2:1,5:2,7:3,8:4,11:5,12:6,13:7,14:8,15:9,16:10,23:11,24:12,25:13,26:14,27:15,28:16};
 const left=points[11],right=points[12];
 if(!left||!right||!left.every(Number.isFinite)||!right.every(Number.isFinite))return out;
 const center=left.map((x,i)=>(x+right[i])/2);
 for(const [target,source] of Object.entries(map)){
  const p=points[source],s=scores[source];
  if(!p||!p.every(Number.isFinite)||!Number.isFinite(s)||s<.35)continue;
  out[Number(target)]={x:p[0]-center[0],y:p[1]-center[1],z:p[2]-center[2],visibility:Math.min(1,s)};
 }
 return out;
}

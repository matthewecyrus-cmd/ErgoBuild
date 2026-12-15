/** Independent camera-space geometry for field QA. No model confidence is an accuracy guarantee. */
export type Point = {x:number;y:number;z:number;visibility?:number};
export type Side = 'left'|'right';
export type Evidence = {source:'pose'|'hand'|'manual'|'unavailable'; visibility?:number; review:boolean; reason:string};
export type JointEvidence = Record<string,Evidence>;
export type HandMeasurement = {bend:number; imageBend:number; association:number};
export type ManualAngles = Partial<Record<'leftWrist'|'rightWrist'|'neckRelativeSigned'|'leftLowerArm'|'rightLowerArm'|'leftUpperArm'|'rightUpperArm',number>>;
import type {SkeletalQuality} from './skeletal-calibration';
export type FrameEvidence = {skeletal?:SkeletalQuality;hands?:Partial<Record<Side,HandMeasurement>>; image?:Point[]; width?:number; height?:number; manual?:ManualAngles};
const sub=(a:Point,b:Point):Point=>({x:a.x-b.x,y:a.y-b.y,z:a.z-b.z});
const mid=(a:Point,b:Point):Point=>({x:(a.x+b.x)/2,y:(a.y+b.y)/2,z:(a.z+b.z)/2});
const norm=(p:Point)=>Math.hypot(p.x,p.y,p.z);
const finite=(p:Point|undefined):p is Point=>!!p && [p.x,p.y,p.z].every(Number.isFinite);
const dot=(a:Point,b:Point)=>a.x*b.x+a.y*b.y+a.z*b.z;
export function directionAngle(a:Point,b:Point):number|undefined {
  if(!finite(a)||!finite(b)||norm(a)<1e-6||norm(b)<1e-6)return undefined;
  return Math.acos(Math.max(-1,Math.min(1,dot(a,b)/(norm(a)*norm(b)))))*180/Math.PI;
}
export function visibility(points:Point[],indices:number[]):number {
  return Math.min(...indices.map(i=>finite(points[i])?Math.max(0,Math.min(1,points[i].visibility??0)):0));
}
export function poseEvidence(points:Point[],isWorld:boolean):JointEvidence {
  const indices:Record<string,number[]>={neckFlexion:[7,8,11,12],trunkFlexion:[11,12,23,24],leftUpperArm:[11,13,23,24,12],rightUpperArm:[12,14,23,24,11],leftLowerArm:[11,13,15],rightLowerArm:[12,14,16],leftKnee:[23,25,27],rightKnee:[24,26,28],hipFlexion:[11,12,23,24,25,26]};
  const out:JointEvidence={};
  for(const [key,ids] of Object.entries(indices)){
    const v=visibility(points,ids);
    out[key]={source:'pose',visibility:v,review:!isWorld||v<.65,reason:!isWorld?'Metric world coordinates unavailable':v<.65?'One or more landmarks have low visibility':'Pose-model estimate; not independently measured'};
  }
  return out;
}
/** Facial vertical axis (eyes-to-mouth) is a head-orientation proxy, distinct
 * from shoulder-to-ear neck-axis translation. Anatomical neutral is not calibrated. */
export function headPitch(points:Point[]):{vertical:number;relative:number;visibility:number}|undefined {
  const v=visibility(points,[0,2,5,7,8,9,10,11,12,23,24]);
  if(v<.5)return;
  const ear=mid(points[7],points[8]), faceForward=points[0].z-ear.z;
  if(Math.abs(faceForward)<.015)return;
  const up=sub(mid(points[2],points[5]),mid(points[9],points[10]));
  const torso=sub(mid(points[11],points[12]),mid(points[23],points[24]));
  if(norm(up)<.015||norm(torso)<.05||up.y<=0)return;
  const sign=Math.sign(faceForward);
  const vertical=Math.atan2(sign*up.z,up.y)*180/Math.PI;
  const relative=vertical-Math.atan2(sign*torso.z,torso.y)*180/Math.PI;
  if(Math.abs(relative)>80||Math.abs(vertical)>80)return;
  return {vertical,relative,visibility:v};
}
type HandResult={landmarks:Point[][];worldLandmarks:Point[][]};
/** Associate unique detected hands with visible body wrists by pixel distance.
 * Hand model world origins differ from pose model origins: only compare vectors.
 * The image-plane estimate is an agreement gate, not ground truth. */
export function matchHands(result:HandResult,pose:Point[],world:Point[],width:number,height:number):Partial<Record<Side,HandMeasurement>>{
  const output:Partial<Record<Side,HandMeasurement>>={};
  if(!(width>0&&height>0))return output;
  const px=(p:Point):Point=>({x:p.x*width,y:p.y*height,z:0});
  const sides=[{side:'left' as const,w:15,e:13},{side:'right' as const,w:16,e:14}];
  const candidates:{side:Side;index:number;distance:number;measure:HandMeasurement}[]=[];
  for(const {side,w,e} of sides){
    if(visibility(pose,[w,e])<.5||!finite(world[w])||!finite(world[e]))continue;
    const wrist=px(pose[w]),elbow=px(pose[e]),fore=sub(wrist,elbow),foreLength=norm(fore);
    if(foreLength<20)continue;
    for(let index=0;index<result.landmarks.length;index++){
      const img=result.landmarks[index],hand=result.worldLandmarks[index];
      if(!img||!hand||![0,5,9,13,17].every(i=>finite(img[i])&&finite(hand[i])))continue;
      const distance=norm(sub(px(img[0]),wrist))/foreLength;
      if(distance>.40)continue;
      const palm=(p:Point[])=>mid(mid(p[5],p[17]),mid(p[9],p[13]));
      const axis2=sub(px(palm(img)),px(img[0])),axis3=sub(palm(hand),hand[0]);
      if(norm(axis2)<9||norm(axis3)<.025||norm(axis3)>.16)continue;
      const imageBend=directionAngle(fore,axis2);
      const bend=directionAngle(sub(world[w],world[e]),axis3);
      if(bend===undefined||imageBend===undefined||bend>90||Math.abs(bend-imageBend)>25)continue;
      candidates.push({side,index,distance,measure:{bend,imageBend,association:distance}});
    }
  }
  // Reject ambiguous matches rather than assigning one hand to both sides.
  for(const side of ['left','right'] as const){
    const sorted=candidates.filter(c=>c.side===side).sort((a,b)=>a.distance-b.distance);
    const best=sorted[0];if(!best)continue;
    if(sorted[1]&&sorted[1].distance-best.distance<.12)continue;
    const other=candidates.filter(c=>c.side!==side&&c.index===best.index).sort((a,b)=>a.distance-b.distance)[0];
    if(other&&other.distance<=best.distance+.12)continue;
    output[side]=best.measure;
  }
  return output;
}
export function validManual(key:string,value:unknown):value is number {
  return typeof value==='number'&&Number.isFinite(value)&&(key==='neckRelativeSigned'?value>=-80&&value<=80:key.includes('UpperArm')?value>=-180&&value<=180:value>=0&&value<=(key.includes('Wrist')?90:key.includes('LowerArm')?150:180));
}

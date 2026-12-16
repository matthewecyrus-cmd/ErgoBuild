/**
 * Landmark-based segment coordinate frames for ergonomic screening.
 * Input: metric Y-up landmarks, level camera assumed. Anatomical right is
 * hip-right minus hip-left; forward = right × up in the normalized convention.
 * Inspired by ISB local-segment frames, NOT an ISB-compliant joint coordinate
 * system: surface landmarks cannot recover bony axes or axial joint rotation.
 */
import type {Point} from './joint-evidence';
export type V={x:number;y:number;z:number};
export type Side='left'|'right';
export type Estimate={degrees:number;visibility:number;review:boolean;reason:string};
export interface SegmentAngles {
 trunkPitch?:Estimate;trunkSide?:Estimate;trunkTwist?:Estimate;
 headPitch?:Estimate;headPitchVertical?:Estimate;headSide?:Estimate;headTwist?:Estimate;
 leftUpper?:Estimate;rightUpper?:Estimate;leftAbduction?:Estimate;rightAbduction?:Estimate;
 leftElbow?:Estimate;rightElbow?:Estimate;leftKnee?:Estimate;rightKnee?:Estimate;
 leftThigh?:Estimate;rightThigh?:Estimate;leftElevation?:Estimate;rightElevation?:Estimate;
 leftCross?:boolean;rightCross?:boolean;
}
export const sub=(a:V,b:V):V=>({x:a.x-b.x,y:a.y-b.y,z:a.z-b.z});
const add=(a:V,b:V):V=>({x:a.x+b.x,y:a.y+b.y,z:a.z+b.z});
const mul=(a:V,k:number):V=>({x:a.x*k,y:a.y*k,z:a.z*k});
const mid=(a:V,b:V)=>mul(add(a,b),.5);
const dot=(a:V,b:V)=>a.x*b.x+a.y*b.y+a.z*b.z;
const cross=(a:V,b:V):V=>({x:a.y*b.z-a.z*b.y,y:a.z*b.x-a.x*b.z,z:a.x*b.y-a.y*b.x});
const len=(a:V)=>Math.hypot(a.x,a.y,a.z);
const unit=(a:V,min=1e-8):V|undefined=>len(a)>=min?mul(a,1/len(a)):undefined;
const project=(v:V,n:V)=>sub(v,mul(n,dot(v,n)));
const deg=(r:number)=>r*180/Math.PI;
const clamp=(x:number)=>Math.max(-1,Math.min(1,x));
const clean=(x:number)=>Math.abs(x)<1e-8?0:x;
const angle=(a:V,b:V)=>clean(deg(Math.atan2(len(cross(a,b)),dot(a,b))));
const signed=(a:V,b:V,n:V)=>clean(deg(Math.atan2(dot(cross(a,b),n),dot(a,b))));
const UP={x:0,y:1,z:0};
function visible(p:Point[],ids:number[]){
 return Math.min(...ids.map(i=>p[i]&&[p[i].x,p[i].y,p[i].z].every(Number.isFinite)&&Number.isFinite(p[i].visibility)?Math.max(0,Math.min(1,p[i].visibility!)):0));
}
function est(value:number,visibility:number,reason:string,alwaysReview=false):Estimate{
 return {degrees:clean(value),visibility,review:alwaysReview||visibility<.65,reason:visibility<.65?'Low landmark visibility; '+reason:reason};
}
type Basis={right:V;up:V;forward:V};
/** Gram-Schmidt: preserve the segment long axis and project its transverse axis. */
function basis(right:V,up:V):Basis|undefined{
 const u=unit(up,.04);if(!u)return;
 const r=unit(project(right,u),.035);if(!r)return;
 return {right:r,up:u,forward:cross(r,u)};
}
/** Rotate by the minimal rotation from a to b, avoiding false twist from tilt.
 * Undefined near antiparallel alignment, where swing axis is indeterminate. */
function swing(v:V,a:V,b:V):V|undefined{
 const k=cross(a,b),c=dot(a,b);
 if(c<-.9999)return;
 return add(add(v,cross(k,v)),mul(cross(k,cross(k,v)),1/(1+c)));
}
function sagittal(v:V,forward:V,up:V):number|undefined{
 const a=dot(v,forward),b=dot(v,up);
 return Math.hypot(a,b)<.15*len(v)?undefined:clean(deg(Math.atan2(a,b)));
}
function coronal(v:V,right:V,up:V){
 return clean(deg(Math.atan2(dot(v,right),dot(v,up))));
}
/** Compute elbow/knee angles from 2D image-plane landmarks.
 * Image landmarks have no depth noise, so the 3-point bend angle is more
 * stable when the arm plane is roughly parallel to the camera plane (side view).
 * Returns only elbow and knee angles; trunk/shoulder need 3D data. */
export function measure2DLimbAngles(p:Point[]):Partial<SegmentAngles>{
 const out:Partial<SegmentAngles>={};
 const valid2d=(ids:number[])=>ids.every(i=>p[i]&&Number.isFinite(p[i].x)&&Number.isFinite(p[i].y)&&(p[i].visibility??0)>=.35);
 const angle2d=(a:Point,b:Point,c:Point)=>{
  // 2D angle: use only x,y, ignore z
  const ux=b.x-a.x,uy=b.y-a.y,vx=c.x-b.x,vy=c.y-b.y;
  const lu=Math.hypot(ux,uy),lv=Math.hypot(vx,vy);
  if(lu<1e-6||lv<1e-6)return undefined;
  const d=(ux*vx+uy*vy)/(lu*lv);
  return clean(deg(Math.acos(Math.max(-1,Math.min(1,d)))));
 };
 for(const side of ['left','right'] as const){
  const off=side==='left'?0:1;
  const elbowIds=[11+off,13+off,15+off];
  if(valid2d(elbowIds)){
   const a=angle2d(p[elbowIds[0]],p[elbowIds[1]],p[elbowIds[2]]);
   if(a!==undefined)out[side==='left'?'leftElbow':'rightElbow']=est(a,visible(p,elbowIds),'2D image-plane bend; foreshortened if arm reaches toward/away from camera');
  }
  const kneeIds=[23+off,25+off,27+off];
  if(valid2d(kneeIds)){
   const a=angle2d(p[kneeIds[0]],p[kneeIds[1]],p[kneeIds[2]]);
   if(a!==undefined)out[side==='left'?'leftKnee':'rightKnee']=est(a,visible(p,kneeIds),'2D image-plane bend');
  }
 }
 return out;
}

export function measureSegments(p:Point[],gravityUp:V=UP):SegmentAngles{
 const out:SegmentAngles={};
 if(!gravityUp||![gravityUp.x,gravityUp.y,gravityUp.z].every(Number.isFinite))return out;
 const g=unit(gravityUp);if(!g)return out;
 const valid=(ids:number[])=>visible(p,ids)>=.35;
 const core=[11,12,23,24];
 // Elbow and knee bend are translation/rotation invariant and do not require a torso frame.
 for(const side of ['left','right'] as const){
  const off=side==='left'?0:1;
  const limb=(a:number,b:number,c:number)=>{
   const ids=[a+off,b+off,c+off];if(!valid(ids))return;
   const u=unit(sub(p[ids[1]],p[ids[0]]),.06),v=unit(sub(p[ids[2]],p[ids[1]]),.06);
   if(u&&v)return est(angle(u,v),visible(p,ids),'3D adjacent-segment bend; axial rotation not measured');
  };
  out[side==='left'?'leftElbow':'rightElbow']=limb(11,13,15);
  out[side==='left'?'leftKnee':'rightKnee']=limb(23,25,27);
 }
 if(!valid(core))return out;
 const pelvisRight=unit(project(sub(p[24],p[23]),g),.055);
 const long=sub(mid(p[11],p[12]),mid(p[23],p[24]));
 if(!pelvisRight||len(long)<.12)return out;
 const pelvis={right:pelvisRight,up:g,forward:cross(pelvisRight,g)};
 const thorax=basis(sub(p[12],p[11]),long);if(!thorax)return out;
 const q=visible(p,core),pitch=sagittal(thorax.up,pelvis.forward,g);
 if(pitch!==undefined)out.trunkPitch=est(pitch,q,'Signed pelvis-relative sagittal inclination; level camera assumed');
 const lat=clean(deg(Math.asin(clamp(dot(thorax.up,pelvis.right)))));
 out.trunkSide=est(lat,q,'Coronal inclination relative to pelvis heading');
 const transported=swing(pelvis.right,g,thorax.up);
 if(transported)out.trunkTwist=est(signed(transported,thorax.right,thorax.up),q,'Relative shoulder/hip axial orientation after removing tilt; not vertebral rotation');
 for(const side of ['left','right'] as const){
  const off=side==='left'?0:1, sign=side==='left'?-1:1;
  const ids=[...core,13+off];
  if(valid(ids)){
   const u=unit(sub(p[13+off],p[11+off]),.06);
   if(u){
    const down=mul(thorax.up,-1),f=sagittal(u,thorax.forward,down);
    const ab=clean(deg(Math.asin(clamp(sign*dot(u,thorax.right)))));
    const v=visible(p,ids),el=angle(down,u);
    out[side==='left'?'leftElevation':'rightElevation']=est(el,v,'Total upper-arm elevation relative to trunk');
    out[side==='left'?'leftAbduction':'rightAbduction']=est(ab,v,'Signed lateral upper-arm component relative to trunk');
    if(f!==undefined)out[side==='left'?'leftUpper':'rightUpper']=est(f,v,'Signed sagittal upper-arm angle relative to trunk; not humeral axial rotation',Math.abs(ab)>70);
   }
  }
  if(valid([...core,15+off,13+off])){
   const fore=unit(sub(p[15+off],p[13+off]),.06);
   if(fore){
    // Forearm points across midline or outside the side of the body.
    const wristLat=dot(sub(p[15+off],mid(p[11],p[12])),thorax.right)*sign;
    const outward=dot(fore,thorax.right)*sign;
    out[side==='left'?'leftCross':'rightCross']=wristLat<0||outward>Math.sin(20*Math.PI/180);
   }
  }
  if(valid([...core,25+off])){
   const thigh=unit(sub(p[25+off],p[23+off]),.06);
   const f=thigh&&sagittal(thigh,thorax.forward,mul(thorax.up,-1));
   if(f!==undefined)out[side==='left'?'leftThigh':'rightThigh']=est(f,visible(p,[...core,25+off]),'Thigh relative to trunk, not isolated hip-joint motion',true);
  }
 }
 const faceIds=[0,2,5,7,8,9,10,...core];
 if(valid(faceIds)){
  const faceUp=sub(mid(p[2],p[5]),mid(p[9],p[10]));
  const face=basis(sub(p[8],p[7]),faceUp);
  const faceForward=sub(p[0],mid(p[7],p[8]));
  // Reject collapsed or reversed head geometry rather than infer facing direction
  // from the camera's depth coordinate.
  if(face&&len(faceUp)>.025&&dot(face.forward,faceForward)>.012){
   const v=visible(p,faceIds);
   const rel=sagittal(face.up,thorax.forward,thorax.up);
   const vert=sagittal(face.up,pelvis.forward,g);
   const rotatedRight=swing(thorax.right,thorax.up,face.up);
   if(rel!==undefined&&Math.abs(rel)<=80)out.headPitch=est(rel,v,'Uncalibrated facial-axis pitch relative to thorax, not clinical cervical ROM',true);
   if(vert!==undefined&&Math.abs(vert)<=80)out.headPitchVertical=est(vert,v,'Facial pitch relative to assumed gravity',true);
   out.headSide=est(clean(deg(Math.asin(clamp(dot(face.up,thorax.right))))),v,'Head lateral tilt proxy',true);
   if(rotatedRight)out.headTwist=est(signed(rotatedRight,face.right,face.up),v,'Head orientation relative to thorax after tilt removal',true);
  }
 }
 return out;
}

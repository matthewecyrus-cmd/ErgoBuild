/**
 * ErgoBuild anatomical measurement candidate. Geometry uses the reflected
 * Y-up convention of COMFI reference extraction. MediaPipe camera world xyz
 * is converted by reflecting y. Never mix normalized image xyz and world xyz.
 * No inference of invisible depth, force or calibrated gravity.
 */
export type V3 = readonly [number, number, number];
export type WorldPoint = {x:number;y:number;z:number;visibility?:number};
export type BodyPoints = Partial<Record<
 'leftShoulder'|'rightShoulder'|'leftElbow'|'rightElbow'|'leftWrist'|'rightWrist'|
 'leftHip'|'rightHip'|'leftKnee'|'rightKnee'|'leftAnkle'|'rightAnkle'|
 'leftHand'|'rightHand'|'head',V3|null>>;
export type Measurements=Record<string,number|null>;
const deg=180/Math.PI;
const dot=(a:V3,b:V3)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a:V3,b:V3):V3=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const sub=(a:V3,b:V3):V3=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const mul=(a:V3,k:number):V3=>[a[0]*k,a[1]*k,a[2]*k];
const middle=(a:V3,b:V3):V3=>[(a[0]+b[0])/2,(a[1]+b[1])/2,(a[2]+b[2])/2];
const clamp=(x:number)=>Math.max(-1,Math.min(1,x));
function valid(a?:V3|null):a is V3{return !!a&&a.length===3&&a.every(Number.isFinite);}
function unit(a?:V3|null):V3|null{if(!valid(a))return null;const n=Math.hypot(...a);return n>1e-8?mul(a,1/n):null;}
function vec(a?:V3|null,b?:V3|null):V3|null{return valid(a)&&valid(b)?sub(b,a):null;}
function mid(a?:V3|null,b?:V3|null):V3|null{return valid(a)&&valid(b)?middle(a,b):null;}
function plane(v:V3|null,n:V3|null):V3|null{return v&&n?unit(sub(v,mul(n,dot(v,n)))):null;}
function angle(a:V3|null,b:V3|null):number|null{const u=unit(a),v=unit(b);return u&&v?Math.atan2(Math.hypot(...cross(u,v)),clamp(dot(u,v)))*deg:null;}
/** Distally directed segments; 0 means straight. */
export function jointFlexion(a?:V3|null,b?:V3|null,c?:V3|null):number|null{return angle(vec(a,b),vec(b,c));}
export function measureBody(p:BodyPoints,gravityUp:V3|null=null):Measurements{
 const hip=mid(p.leftHip,p.rightHip),thorax=mid(p.leftShoulder,p.rightShoulder);
 const spine=unit(vec(hip,thorax)),down=spine?mul(spine,-1):null;
 const hipAxis=vec(p.leftHip,p.rightHip),shoulderAxis=vec(p.leftShoulder,p.rightShoulder);
 const hipTrans=plane(hipAxis,spine),shoulderTrans=plane(shoulderAxis,spine);
 const torsoForward=shoulderTrans&&spine?unit(cross(shoulderTrans,spine)):null;
 const up=unit(gravityUp),hipHorizontal=plane(hipAxis,up);
 const forward=hipHorizontal&&up?unit(cross(hipHorizontal,up)):null;
 const result:Measurements={
  trunkPitch:spine&&up&&forward?Math.atan2(dot(spine,forward),dot(spine,up))*deg:null,
  trunkSide:spine&&hipHorizontal?Math.asin(clamp(dot(spine,hipHorizontal)))*deg:null,
  trunkInclination:angle(spine,up),
  trunkRotation:hipTrans&&shoulderTrans&&spine?Math.atan2(dot(cross(hipTrans,shoulderTrans),spine),clamp(dot(hipTrans,shoulderTrans)))*deg:null,
  // Asymmetry proxy, not a true bilateral shrug measurement.
  shoulderLineTilt:shoulderAxis&&spine&&unit(shoulderAxis)?Math.asin(clamp(dot(unit(shoulderAxis)!,spine)))*deg:null,
  leftShoulderRaised:null,rightShoulderRaised:null,
  neckInclination:angle(vec(thorax,p.head),spine),neckFlexion:null,neckRotation:null,neckSideBend:null,
  leftWristFlexion:null,rightWristFlexion:null,leftWristDeviation:null,rightWristDeviation:null,
  leftForearmTwist:null,rightForearmTwist:null,legSupport:null
 };
 for(const side of ['left','right'] as const){
  const s=p[`${side}Shoulder`],e=p[`${side}Elbow`],w=p[`${side}Wrist`];
  const h=p[`${side}Hip`],k=p[`${side}Knee`],a=p[`${side}Ankle`];
  const arm=unit(vec(s,e));
  result[`${side}Elbow`]=jointFlexion(s,e,w);
  result[`${side}Knee`]=jointFlexion(h,k,a);
  result[`${side}Elevation`]=angle(down,arm);
  const f=arm&&torsoForward?dot(arm,torsoForward):null,d=arm&&down?dot(arm,down):null;
  result[`${side}Upper`]=f!==null&&d!==null&&Math.hypot(f,d)>=.15?Math.atan2(f,d)*deg:null;
  result[`${side}ArmLateralDeparture`]=arm&&shoulderTrans?Math.asin(clamp(dot(arm,shoulderTrans)*(side==='left'?-1:1)))*deg:null;
  // A hand point supports unsigned bend only, not flexion vs deviation or axial twist.
  result[`${side}WristBend`]=jointFlexion(e,w,p[`${side}Hand`]);
 }
 return result;
}
/** Adapter for the existing app. Gravity is explicit; there is no assumed world vertical.
 * If minVisibility is requested, absent/nonfinite visibility fails the gate.
 */
export function measureMediaPipeWorld(lm:readonly(WorldPoint|null|undefined)[],
 options:{gravityUp?:V3|null;minVisibility?:number}={}):Measurements{
 const ids:Record<string,number>={leftShoulder:11,rightShoulder:12,leftElbow:13,rightElbow:14,
  leftWrist:15,rightWrist:16,leftHip:23,rightHip:24,leftKnee:25,rightKnee:26,leftAnkle:27,rightAnkle:28,leftHand:19,rightHand:20};
 const from=(i:number):V3|null=>{
  const q=lm[i];if(!q||(options.minVisibility!==undefined&&(!Number.isFinite(q.visibility)||q.visibility!<options.minVisibility)))return null;
  const v:V3=[q.x,-q.y,q.z];return valid(v)?v:null;
 };
 const points:BodyPoints={};
 for(const [name,id]of Object.entries(ids))points[name as keyof BodyPoints]=from(id);
 points.head=mid(from(7),from(8));
 return measureBody(points,options.gravityUp??null);
}

import {mapRtmw3dToMediaPipeStyle,type PoseBackend,type PoseFrame,type Point3} from './interface';
/** RTMW3D-X SimCC codec: 288x384 image crop; depth range ±2.1744869 m.
 * Reference: OpenMMLab projects/rtmpose3d/rtmpose3d/simcc_3d_label.py;
 * Tau-J/rtmlib rtmpose3d.py. X/Y are pixels, NOT metric coordinates.
 * Pinhole reconstruction uses explicitly assumed intrinsics/root depth.
 * This is a research candidate, not a calibrated measurement system. */
import {reconstructWithBonePrior} from './camera-reconstruction';
import type {BoneReference} from './inverse-kinematics';
export const W=288,H=384,Z_RANGE=2.1744869;
export type Box={originX:number;originY:number;width:number;height:number};
export type Crop={x:number;y:number;w:number;h:number};
export type TensorOut={dims:readonly number[];data:ArrayLike<number>};
export type Decode={pixel:readonly [number,number];depth:number;score:number};
export function cropFor(b:Box):Crop {
 if(![b.originX,b.originY,b.width,b.height].every(Number.isFinite)||b.width<=0||b.height<=0)throw Error('Invalid detection box');
 const h=Math.max(b.height,b.width*H/W)*1.25,w=h*W/H;
 return {x:b.originX+(b.width-w)/2,y:b.originY+(b.height-h)/2,w,h};
}
function peak(t:TensorOut,j:number):[number,number]{
 const n=t.dims[2];let k=-1,v=-Infinity;
 for(let i=0;i<n;i++){const x=t.data[j*n+i];if(!Number.isFinite(x))throw Error('Nonfinite SimCC tensor');if(x>v){v=x;k=i;}}
 return [k,v];
}
export function decodeSimCC(x:TensorOut,y:TensorOut,z:TensorOut,c:Crop):Decode[]{
 for(const [t,n] of [[x,576],[y,768],[z,576]] as const){
  if(t.dims.length!==3||t.dims[0]!==1||t.dims[1]!==133||t.dims[2]!==n||t.data.length!==133*n)throw Error('Unexpected RTMW3D tensor shape '+t.dims);
 }
 return Array.from({length:133},(_,j)=>{
  const [ix,sx]=peak(x,j),[iy,sy]=peak(y,j),[iz]=peak(z,j);
  return {pixel:[c.x+ix/576*c.w,c.y+iy/768*c.h],depth:(iz/288-1)*Z_RANGE,score:Math.max(0,Math.min(1,sx,sy))};
 });
}
export type Reconstruction='pinhole'|'crop-scale';
export function reconstruct(joints:Decode[],crop:Crop,width:number,height:number,mode:Reconstruction):Point3[]{
 // Pinhole hypothesis: focal/size ratio from upstream default camera;
 // root distance is assumed from training mean, not a ground truth input.
 // Alternative: fixed nominal crop extent 2.0 m; no subject-specific fit.
 const f=1.12*Math.max(width,height),root=5.14388;
 return joints.map(j=>{
  const [u,v]=j.pixel,d=root+j.depth;
  if(mode==='pinhole')return [(u-width/2)*d/f,(v-height/2)*d/f,j.depth];
  const scale=2/crop.h;
  return [(u-crop.x)*scale,(v-crop.y)*scale,j.depth];
 });
}
type Session={inputNames:readonly string[];outputNames:readonly string[];run(feeds:Record<string,unknown>):Promise<Record<string,TensorOut>>;release():Promise<void>};
type Runtime={create(model:string):Promise<Session>;tensor(data:Float32Array,dims:number[]):unknown};
type Detector={detect(image:HTMLCanvasElement):Box|null;close():void};
export class Rtmw3dBackend implements PoseBackend{
 readonly name='rtmw3d';
 private session:Session|null=null; private cropCanvas:HTMLCanvasElement|null=null;
 private last: {joints:Decode[];crop:Crop;width:number;height:number}|null=null;
 constructor(private runtime:Runtime,private detector:Detector,private model='/rtm/pose.onnx'){}
 async init(){
  if(this.session)throw Error('RTMW3D already initialized');
  this.session=await this.runtime.create(this.model);
  if(this.session.inputNames.length!==1||this.session.outputNames.length!==3)throw Error('Unexpected RTMW3D model IO');
  this.cropCanvas=document.createElement('canvas');this.cropCanvas.width=W;this.cropCanvas.height=H;
 }
 async processFrame(image:HTMLCanvasElement,timestampMs:number):Promise<PoseFrame|null>{
  this.last=null;
  if(!this.session||!this.cropCanvas)throw Error('RTMW3D not initialized');
  const b=this.detector.detect(image);if(!b)return null;
  const crop=cropFor(b),ctx=this.cropCanvas.getContext('2d',{willReadFrequently:true});
  if(!ctx)throw Error('Canvas unavailable');
  ctx.fillStyle='#000';ctx.fillRect(0,0,W,H);
  ctx.drawImage(image,-crop.x*W/crop.w,-crop.y*H/crop.h,image.width*W/crop.w,image.height*H/crop.h);
  const rgba=ctx.getImageData(0,0,W,H).data,n=W*H,buf=new Float32Array(n*3);
  const means=[123.675,116.28,103.53],std=[58.395,57.12,57.375];
  for(let c=0;c<3;c++)for(let i=0;i<n;i++)buf[c*n+i]=(rgba[4*i+c]-means[c])/std[c];
  const out=await this.session.run({[this.session.inputNames[0]]:this.runtime.tensor(buf,[1,3,H,W])});
  // X and Z share 576 bins; shape alone cannot distinguish them.
  // Use names when present; otherwise the pinned export's documented X,Y,Z order.
  const names=this.session.outputNames;
  const axis=(a:string,i:number)=>names.find(n=>new RegExp('(^|[_./])'+a+'$','i').test(n))??names[i];
  const axes=[axis('x',0),axis('y',1),axis('z',2)];
  if(new Set(axes).size!==3)throw Error('Ambiguous output axes '+names.join(','));
  const joints=decodeSimCC(out[axes[0]],out[axes[1]],out[axes[2]],crop);
  this.last={joints,crop,width:image.width,height:image.height};
  return this.variant(timestampMs,'pinhole');
 }
 variant(timestampMs:number,mode:Reconstruction):PoseFrame|null{
  if(!this.last)return null;
  const {joints,crop,width,height}=this.last;
  const landmarks=mapRtmw3dToMediaPipeStyle(reconstruct(joints,crop,width,height,mode),joints.map(j=>j.score));
  const confidence=[11,12,23,24].reduce((n,i)=>n+landmarks[i].visibility,0)/4;
  return {landmarks,timestampMs,source:'rtmw3d_'+mode,confidence};
 }
 priorVariant(timestampMs:number,refs:BoneReference[]):PoseFrame|null{
  if(!this.last)return null;
  const {joints,width,height}=this.last;
  const fitted=reconstructWithBonePrior(joints,width,height,refs);
  if(!fitted)return null;
  const landmarks=mapRtmw3dToMediaPipeStyle(fitted.points,joints.map(j=>j.score));
  const confidence=[11,12,23,24].reduce((s,i)=>s+landmarks[i].visibility,0)/4;
  return {landmarks,timestampMs,source:'rtmw3d_boneprior',confidence};
 }
 async close(){try{await this.session?.release()}finally{this.session=null;this.last=null;this.detector.close();}}
}

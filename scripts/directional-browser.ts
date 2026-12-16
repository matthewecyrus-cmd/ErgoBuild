import {FilesetResolver,PoseLandmarker} from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web';
import {Rtmw3dBackend,type Box} from '../client/src/lib/pose/rtmw3d-backend';
import {alternatives,flatten} from '../client/src/lib/measurement-candidates';
import {measureSegments} from '../client/src/lib/segment-kinematics';
import {computeSnapshot,normalizeMediaPipeWorld,DEFAULT_TASK_PROFILE} from '../client/src/lib/ergo-engine';
import {estimateBoneReferences,refineSkeleton} from '../client/src/lib/pose/inverse-kinematics';
import {TemporalOptimizer} from '../client/src/lib/pose/temporal-optimizer';
import {evaluateExperimentalCorrection,type ExperimentalBundle} from '../client/src/lib/pose/learned-correction';
import {ANGLE_KEYS,smoothMotion,reconstructMotion,type Angles} from '../client/src/lib/pose/motion-reconstruction';
import type {Landmark} from '../client/src/lib/pose/interface';
import {fuseDirectional,shouldAnchor,type Observations,type Fused} from '../client/src/lib/pose/bidirectional-motion';
ort.env.wasm.wasmPaths='/ort/';ort.env.wasm.numThreads=1;
const missing=():Landmark[]=>Array.from({length:33},()=>({x:NaN,y:NaN,z:NaN,visibility:0}));
type Frame={id:string;subject:string;task:string;camera:number;frame:number;sourceTime:number;image:string};
type Row=Frame&{candidates:Record<string,Angles>;anchorFrame:boolean;denseAnchorFrame?:boolean;latency:Record<string,number>};
const key=(r:Frame)=>[r.subject,r.task,r.camera].join('|');
const readImage=async(r:Frame)=>{const i=new Image();i.src='/'+r.image;await i.decode();return i;};
function crop(raw:Landmark[],w:number,h:number):Box|null{
 const pts=raw.filter((p,i)=>[0,11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32].includes(i)&&p.visibility>=.3&&Number.isFinite(p.x)&&Number.isFinite(p.y));
 if(pts.length<8)return null;
 const xs=pts.map(p=>p.x*w),ys=pts.map(p=>p.y*h),x=Math.min(...xs),y=Math.min(...ys),bw=Math.max(...xs)-x,bh=Math.max(...ys)-y;
 return bw>10&&bh>30?{originX:x,originY:y,width:bw,height:bh}:null;
}
export async function evaluate(){
 const manifest=await (await fetch('/manifest.json')).json();
 if(manifest.split!=='temporal-development'||manifest.subjects.length!==1||manifest.frames.some((f:Frame&{expected?:unknown})=>f.expected!==undefined))throw Error('Invalid or unblinded temporal manifest');
 const bundle:ExperimentalBundle=await (await fetch('/learned-models.json')).json();
 const vision=await FilesetResolver.forVisionTasks('/mediapipe/wasm');
 const make=async(model:'full'|'heavy',mode:'IMAGE'|'VIDEO')=>PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:'/mediapipe/models/pose_landmarker_'+model+'.task',delegate:'CPU'},runningMode:mode,numPoses:1,minPoseDetectionConfidence:.3,minPosePresenceConfidence:.3,minTrackingConfidence:.3});
 const full=await make('full','IMAGE'),heavy=await make('heavy','IMAGE');
 let activeBox:Box|null=null;
 const rtm=new Rtmw3dBackend({create:async model=>await ort.InferenceSession.create(model,{executionProviders:['wasm']}) as any,tensor:(data,dims)=>new ort.Tensor('float32',data,dims)},{detect:()=>activeBox,close:()=>{}});
 const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');if(!ctx)throw Error('No canvas');
 const rows:Row[]=[];
 const measure=(p:Landmark[])=>flatten(measureSegments(normalizeMediaPipeWorld(p)));
 const observe=(p:Landmark[]):Observations=>Object.fromEntries(Object.entries(measureSegments(normalizeMediaPipeWorld(p))).filter(([k,v])=>ANGLE_KEYS.includes(k as any)&&v&&typeof v==='object'&&Number.isFinite((v as any).degrees))) as Observations;
 const combinePoints=(world:Landmark[]|undefined,raw:Landmark[]|undefined):Landmark[]=>world?.length&&raw?.length?world.map((p,j)=>({...p,visibility:Math.min(p.visibility??0,raw[j]?.visibility??0)})):missing();
 try{
  await rtm.init();
  for(const trial of manifest.trials){
   const frames:Frame[]=manifest.frames.filter((r:Frame)=>key(r)===key(trial));
   if(!frames.length||frames.some((r,i)=>i>0&&r.frame-frames[i-1].frame!==4))throw Error('Noncontinuous source sequence');
   const video=await make('full','VIDEO'),filter=new TemporalOptimizer();
   const trialRows:Row[]=[],worlds:Landmark[][]=[],boxes:(Box|null)[]=[],directional:Observations[][]=[],fused:Fused[]=[];
   try{
    for(let i=0;i<frames.length;i++){
     const f=frames[i],img=await readImage(f),r:Row={...f,candidates:{},anchorFrame:i%10===0||i===frames.length-1,latency:{}};
     const t=performance.now(),d=full.detect(img);r.latency.image=performance.now()-t;
     const raw=d.landmarks?.[0],world=d.worldLandmarks?.[0];
     boxes.push(raw?.length?crop(raw,img.naturalWidth,img.naturalHeight):null);
     if(raw?.length&&world?.length){
      const visibility=[11,12,23,24,25,26].reduce((s,j)=>s+(raw[j]?.visibility??0),0)/6;
      if(visibility>=.35&&computeSnapshot(normalizeMediaPipeWorld(world),DEFAULT_TASK_PROFILE,undefined,true,{image:raw})){
       const v=alternatives(raw,world,img.naturalWidth/img.naturalHeight,'full');
       for(const [n,a] of Object.entries(v))r.candidates['full_'+n]=flatten(a);
       if(r.anchorFrame)worlds.push(world.map((p,j)=>({...p,visibility:Math.min(p.visibility??0,raw[j]?.visibility??0)})));
      }
     }
     const vt=performance.now(),v=video.detectForVideo(img,f.sourceTime*1000);r.latency.video=performance.now()-vt;
     const vw=v.worldLandmarks?.[0],vr=v.landmarks?.[0];
     const p=combinePoints(vw,vr);directional.push([observe(p)]);
     if(!boxes[i]&&vr?.length)boxes[i]=crop(vr,img.naturalWidth,img.naturalHeight);
     r.candidates.video_raw=measure(p);
     r.candidates.video_oneeuro=measure(filter.optimize(p,f.sourceTime*1000));
     trialRows.push(r);
    }
   }finally{video.close();}
   // Three independent tracking runs, each with isolated state and increasing
   // synthetic processing timestamps. Reverse order maps back to original frame IDs.
   for(const [name,model,reverse] of [['full_reverse','full',true],['heavy_forward','heavy',false],['heavy_reverse','heavy',true]] as const){
    const tracker=await make(model,'VIDEO');
    try{
     for(let n=0;n<trialRows.length;n++){
      const i=reverse?trialRows.length-1-n:n,r=trialRows[i],img=await readImage(r);
      const t=performance.now(),d=tracker.detectForVideo(img,n*100);
      r.latency[name]=performance.now()-t;
      const raw=d.landmarks?.[0],world=d.worldLandmarks?.[0],p=combinePoints(world,raw);
      directional[i].push(observe(p));r.candidates[name]=measure(p);
      if(!boxes[i]&&raw?.length)boxes[i]=crop(raw,img.naturalWidth,img.naturalHeight);
     }
    }finally{tracker.close();}
   }
   let last=-100;
   for(let i=0;i<trialRows.length;i++){
    const r=trialRows[i],f=fuseDirectional(directional[i]);fused.push(f);
    r.candidates.directional_fused=f.angles;r.candidates.direction_count=f.count;r.candidates.direction_disagreement=f.disagreement;
    r.denseAnchorFrame=shouldAnchor(i,last,trialRows.length,f);
    if(r.denseAnchorFrame)last=i;
   }
   const refs=estimateBoneReferences(worlds);
   for(let i=0;i<trialRows.length;i++){
    const r=trialRows[i];if(!r.denseAnchorFrame)continue;
    const img=await readImage(r),h=heavy.detect(img),raw=h.landmarks?.[0],world=h.worldLandmarks?.[0];
    if(raw?.length&&world?.length){
     const visibility=[11,12,23,24,25,26].reduce((s,j)=>s+(raw[j]?.visibility??0),0)/6;
     if(visibility>=.35&&computeSnapshot(normalizeMediaPipeWorld(world),DEFAULT_TASK_PROFILE,undefined,true,{image:raw})){
      const v=alternatives(raw,world,img.naturalWidth/img.naturalHeight,'heavy');
      for(const [n,a] of Object.entries(v))r.candidates['heavy_'+n]=flatten(a);
     }
    }
    canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;ctx.drawImage(img,0,0);activeBox=boxes[i];
    const t=performance.now(),frame=await rtm.processFrame(canvas,r.sourceTime*1000);r.latency.anchor=performance.now()-t;
    if(frame){
     r.candidates.rtmw3d_posecrop_pinhole=measure(frame.landmarks);
     r.candidates.rtmw3d_posecrop_ik=measure(refineSkeleton(frame.landmarks,refs).points);
     const prior=rtm.priorVariant(r.sourceTime*1000,refs);
     if(prior)r.candidates.rtmw3d_posecrop_prior=measure(prior.landmarks);
    }
    const learned:Angles={};
    for(const k of ANGLE_KEYS){const a=evaluateExperimentalCorrection(bundle,r.candidates,k,'multimodel');if(a!==undefined)learned[k]=a;}
    r.candidates.dense_anchor=learned;
    if(r.anchorFrame)r.candidates.learned_anchor=learned;
   }
   const motion=trialRows.map(r=>({t:r.sourceTime,angles:r.candidates.video_raw,anchor:r.candidates.learned_anchor}));
   const smooth=smoothMotion(motion);
   const hybrid=reconstructMotion(motion),hybridSmooth=reconstructMotion(motion.map((r,i)=>({...r,angles:smooth[i]})));
   const rawAnchor=reconstructMotion(motion.map((r,i)=>({...r,anchor:trialRows[i].anchorFrame?trialRows[i].candidates.rtmw3d_posecrop_pinhole:undefined})));
   const dir=trialRows.map((r,i)=>({t:r.sourceTime,angles:fused[i].angles,anchor:r.candidates.learned_anchor}));
   const dirSmooth=smoothMotion(dir);
   const dir1hz=reconstructMotion(dir.map((r,i)=>({...r,angles:dirSmooth[i]})));
   const forwardDense=reconstructMotion(motion.map((r,i)=>({...r,angles:smooth[i],anchor:trialRows[i].candidates.dense_anchor})));
   const dirDense=reconstructMotion(dir.map((r,i)=>({...r,angles:dirSmooth[i],anchor:trialRows[i].candidates.dense_anchor})));
   for(let i=0;i<trialRows.length;i++){
    const r=trialRows[i];r.candidates.video_localfit=smooth[i];r.candidates.motion_learned=hybrid[i];r.candidates.motion_learned_smooth=hybridSmooth[i];r.candidates.motion_raw_rtm=rawAnchor[i];r.candidates.directional_smooth=dirSmooth[i];r.candidates.motion_directional_1hz=dir1hz[i];r.candidates.motion_forward_dense=forwardDense[i];r.candidates.motion_directional_dense=dirDense[i];
   }
   rows.push(...trialRows);
   console.log('TEMPORAL TRIAL',key(trial),trialRows.length,'frames',trialRows.filter(r=>r.anchorFrame).length,'anchors, dense',trialRows.filter(r=>r.denseAnchorFrame).length);
  }
 }finally{await rtm.close();full.close();heavy.close();}
 return {split:manifest.split,subjects:manifest.subjects,trials:manifest.trials,rows};
}
(globalThis as any).evaluate=evaluate;

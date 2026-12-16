import {FilesetResolver,PoseLandmarker,ObjectDetector} from '@mediapipe/tasks-vision';
import {alternatives,combine,flatten} from '../client/src/lib/measurement-candidates';
import type {SegmentAngles} from '../client/src/lib/segment-kinematics';
import {computeSnapshot,normalizeMediaPipeWorld,DEFAULT_TASK_PROFILE} from '../client/src/lib/ergo-engine';
import * as ort from 'onnxruntime-web';
import {Rtmw3dBackend,type Box} from '../client/src/lib/pose/rtmw3d-backend';
import {measureSegments} from '../client/src/lib/segment-kinematics';
import type {Landmark} from '../client/src/lib/pose/interface';
import {estimateBoneReferences,refineSkeleton} from '../client/src/lib/pose/inverse-kinematics';
import {fuseAngles} from '../client/src/lib/pose/adaptive-model-fusion';
ort.env.wasm.wasmPaths='/ort/';
ort.env.wasm.numThreads=1;
type Variants=ReturnType<typeof alternatives>;
export async function evaluate(){
 const manifest=await (await fetch('/manifest.json')).json();
 const allowed=manifest.split==='development'?['1012','1118']:manifest.split==='development-expanded'?['1012','1118','1508','1602']:null;
 const excluded=['1012','1118','1508','1602'];
 if(manifest.split==='verification'){
  if(manifest.subjects.length!==4||new Set(manifest.subjects).size!==4||manifest.subjects.some((s:string)=>excluded.includes(s))||manifest.frames.some((r:any)=>'expected' in r||!manifest.subjects.includes(r.subject)))throw Error('Expected four disjoint verification participants with hidden reference angles');
 }else if(!allowed||manifest.subjects.length!==allowed.length||allowed.some(s=>!manifest.subjects.includes(s)))throw Error('Expected exact development cohort');
 const vision=await FilesetResolver.forVisionTasks('/mediapipe/wasm');
 const rows=manifest.frames.map((f:any)=>({...f,candidates:{},quality:{}}));
 const fullWorld:(Landmark[]|null)[]=rows.map(()=>null);
 const trialKey=(r:any)=>[r.subject,r.task,r.camera].join('|');
 const fullBoxes:(Box|null)[]=rows.map(()=>null);
 const states:Record<string,Variants>[] = rows.map(()=>({}));
 for(const model of ['full','heavy'] as const){
  const pose=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:'/mediapipe/models/pose_landmarker_'+model+'.task',delegate:'CPU'},runningMode:'IMAGE',numPoses:1,minPoseDetectionConfidence:.3,minPosePresenceConfidence:.3,minTrackingConfidence:.3});
  try{
   for(let i=0;i<rows.length;i++){
    const r=rows[i],img=new Image();img.src='/'+r.image;await img.decode();
    const start=performance.now(),det=pose.detect(img),elapsed=performance.now()-start;
    const raw=det.landmarks?.[0],world=det.worldLandmarks?.[0];
    r.quality[model]={detected:!!raw?.length&&!!world?.length,elapsedMs:elapsed,accepted:false};
    if(model==='full'&&raw?.length){
     // Independent candidate: use only 2D pose landmarks for crop; no reference or MP depth.
     const pts=raw.filter((p,j)=>[0,11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32].includes(j)
      &&(p.visibility??0)>=.3&&Number.isFinite(p.x)&&Number.isFinite(p.y));
     if(pts.length>=8){
      const xs=pts.map(p=>p.x*img.naturalWidth),ys=pts.map(p=>p.y*img.naturalHeight);
      const x=Math.min(...xs),y=Math.min(...ys),w=Math.max(...xs)-x,h=Math.max(...ys)-y;
      if(w>10&&h>30)fullBoxes[i]={originX:x,originY:y,width:w,height:h};
     }
    }
    if(!raw?.length||!world?.length)continue;
    const visibility=[11,12,23,24,25,26].reduce((n,j)=>n+(raw[j]?.visibility??0),0)/6;
    if(visibility<.35)continue;
    // Same snapshot admission gate as the original evaluation, regardless of candidate.
    if(!computeSnapshot(normalizeMediaPipeWorld(world),DEFAULT_TASK_PROFILE,undefined,true,{image:raw}))continue;
    r.quality[model].accepted=true;
    if(model==='full')fullWorld[i]=world.map((p,j)=>({...p,visibility:Math.min(p.visibility??0,raw[j]?.visibility??0)}));
    const v=alternatives(raw,world,img.naturalWidth/img.naturalHeight,model);states[i][model]=v;
    for(const [name,est] of Object.entries(v))r.candidates[model+'_'+name]=flatten(est);
   }
  }finally{pose.close();}
 }
 for(let i=0;i<rows.length;i++){
  const f=states[i].full,h=states[i].heavy;
  for(const mode of ['preferred','weighted','agreement'] as const){
   rows[i].candidates['ensemble_'+mode]=flatten(combine(f?.base??{},h?.base??{},mode));
   rows[i].candidates['calibrated_ensemble_'+mode]=flatten(combine(f?.calibrated??{},h?.calibrated??{},mode));
  }
 }
 const refsByTrial=new Map<string,ReturnType<typeof estimateBoneReferences>>();
 for(const key of new Set<string>(rows.map(trialKey))){
  const frames:Landmark[][]=[];
  for(let i=0;i<rows.length;i++)if(trialKey(rows[i])===key&&fullWorld[i])frames.push(fullWorld[i]!);
  refsByTrial.set(key,estimateBoneReferences(frames));
 }
 for(let i=0;i<rows.length;i++){
  const world=fullWorld[i];if(!world)continue;
  const fit=refineSkeleton(world,refsByTrial.get(trialKey(rows[i]))??[]);
  rows[i].candidates.full_ik=flatten(measureSegments(normalizeMediaPipeWorld(fit.points)));
 }
 const object=await ObjectDetector.createFromOptions(vision,{baseOptions:{modelAssetPath:'/rtm/person.tflite',delegate:'CPU'},runningMode:'IMAGE',categoryAllowlist:['person'],scoreThreshold:.5,maxResults:5});
 let activeBox:Box|null=null;
 const rtm=new Rtmw3dBackend({
  create:async model=>await ort.InferenceSession.create(model,{executionProviders:['wasm']}) as any,
  tensor:(data,dims)=>new ort.Tensor('float32',data,dims)
 },{
  detect:()=>activeBox,
  close:()=>object.close()
 });
 try{
  await rtm.init();
  const canvas=document.createElement('canvas');
  const ctx=canvas.getContext('2d');if(!ctx)throw Error('Canvas unavailable');
  for(let i=0;i<rows.length;i++){
   const row=rows[i];
   const img=new Image();img.src='/'+row.image;await img.decode();
   canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;ctx.drawImage(img,0,0);
   const detStart=performance.now();
   const ds=object.detect(canvas).detections.filter(d=>d.categories.some(c=>c.categoryName==='person'));
   const detMs=performance.now()-detStart;
   const strict=ds.length===1?ds[0].boundingBox??null:null;
   row.detectorDiagnostic={personCount:ds.length,strictBox:!!strict,poseBox:!!fullBoxes[i],detectorMs:detMs};
   for(const [label,box] of [['rtmw3d',strict],['rtmw3d_posecrop',fullBoxes[i]]] as const){
    activeBox=box;
    const start=performance.now();
    const frame=await rtm.processFrame(canvas,row.sourceTime*1000);
    row.quality[label]={detected:!!frame,elapsedMs:performance.now()-start+(label==='rtmw3d'?detMs:row.quality.full.elapsedMs),accepted:false};
    if(!frame)continue;
    const refs=refsByTrial.get(trialKey(row))??[];
    for(const mode of ['pinhole','crop-scale'] as const){
     const variant=rtm.variant(row.sourceTime*1000,mode);
     if(!variant)continue;
     const estimate=flatten(measureSegments(normalizeMediaPipeWorld(variant.landmarks)));
     row.candidates[label+'_'+mode]=estimate;
     if(Object.keys(estimate).length)row.quality[label].accepted=true;
     if(label==='rtmw3d_posecrop'&&mode==='pinhole'){
      const fit=refineSkeleton(variant.landmarks,refs);
      row.candidates.rtmw3d_posecrop_ik=flatten(measureSegments(normalizeMediaPipeWorld(fit.points)));
     }
    }
    if(label==='rtmw3d_posecrop'){
     const prior=rtm.priorVariant(row.sourceTime*1000,refs);
     if(prior){
      const angles=measureSegments(normalizeMediaPipeWorld(prior.landmarks));
      row.candidates.rtmw3d_posecrop_prior=flatten(angles);
      const fit=refineSkeleton(prior.landmarks,refs);
      row.candidates.rtmw3d_posecrop_prior_ik=flatten(measureSegments(normalizeMediaPipeWorld(fit.points)));
      row.candidates.fusion_prior_mean=flatten(fuseAngles(states[i].full?.base??{},angles,'mean'));
      row.candidates.fusion_prior_rtmfirst=flatten(fuseAngles(states[i].full?.base??{},angles,'rtm-first'));
     }
    }
   }
   // Explicit fallback candidate must count all reference opportunities.
   if(!row.candidates.fusion_prior_mean)row.candidates.fusion_prior_mean=flatten(states[i].full?.base??{});
   if(!row.candidates.fusion_prior_rtmfirst)row.candidates.fusion_prior_rtmfirst=flatten(states[i].full?.base??{});
  }
 }finally{await rtm.close();}
 return {dataset:manifest.dataset,split:manifest.split,subjects:manifest.subjects,trials:manifest.trials,rows};
}
(globalThis as any).evaluate=evaluate;

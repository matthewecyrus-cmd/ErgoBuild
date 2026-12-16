import {FilesetResolver,PoseLandmarker} from '@mediapipe/tasks-vision';
import {alternatives,combine,flatten} from '../client/src/lib/measurement-candidates';
import type {SegmentAngles} from '../client/src/lib/segment-kinematics';
import {computeSnapshot,normalizeMediaPipeWorld,DEFAULT_TASK_PROFILE} from '../client/src/lib/ergo-engine';
type Variants=ReturnType<typeof alternatives>;
export async function evaluate(){
 const manifest=await (await fetch('/manifest.json')).json();
 if(manifest.split!=='holdout'||manifest.subjects.some((s:string)=>['1012','1118'].includes(s)))throw Error('Not a disjoint held-out set');
 const vision=await FilesetResolver.forVisionTasks('/mediapipe/wasm');
 const rows=manifest.frames.map((f:any)=>({...f,candidates:{},quality:{}}));
 const states:Record<string,Variants>[] = rows.map(()=>({}));
 for(const model of ['full','heavy'] as const){
  const pose=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:'/mediapipe/models/pose_landmarker_'+model+'.task',delegate:'CPU'},runningMode:'IMAGE',numPoses:1,minPoseDetectionConfidence:.3,minPosePresenceConfidence:.3,minTrackingConfidence:.3});
  try{
   for(let i=0;i<rows.length;i++){
    const r=rows[i],img=new Image();img.src='/'+r.image;await img.decode();
    const start=performance.now(),det=pose.detect(img),elapsed=performance.now()-start;
    const raw=det.landmarks?.[0],world=det.worldLandmarks?.[0];
    r.quality[model]={detected:!!raw?.length&&!!world?.length,elapsedMs:elapsed,accepted:false};
    if(!raw?.length||!world?.length)continue;
    const visibility=[11,12,23,24,25,26].reduce((n,j)=>n+(raw[j]?.visibility??0),0)/6;
    if(visibility<.35)continue;
    // Same snapshot admission gate as the original evaluation, regardless of candidate.
    if(!computeSnapshot(normalizeMediaPipeWorld(world),DEFAULT_TASK_PROFILE,undefined,true,{image:raw}))continue;
    r.quality[model].accepted=true;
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
 return {dataset:manifest.dataset,split:manifest.split,subjects:manifest.subjects,trials:manifest.trials,rows};
}
(globalThis as any).evaluate=evaluate;

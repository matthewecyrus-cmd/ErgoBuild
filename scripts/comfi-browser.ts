import {FilesetResolver,PoseLandmarker} from '@mediapipe/tasks-vision';
import {computeSnapshot,normalizeMediaPipeWorld,DEFAULT_TASK_PROFILE} from '../client/src/lib/ergo-engine';
import {SegmentCalibration} from '../client/src/lib/skeletal-calibration';
import {measureSegments} from '../client/src/lib/segment-kinematics';
export async function evaluate(){
 const manifest=await (await fetch('/manifest.json')).json();
 const vision=await FilesetResolver.forVisionTasks('/mediapipe/wasm');
 const pose=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:'/mediapipe/models/pose_landmarker_full.task',delegate:'CPU'},runningMode:'IMAGE',numPoses:1,minPoseDetectionConfidence:.3,minPosePresenceConfidence:.3,minTrackingConfidence:.3});
 const rows=[];let prev='',cal=new SegmentCalibration();
 for(const f of manifest.frames){
  const key=f.subject+'-'+f.task+'-'+f.camera;
  if(key!==prev){cal=new SegmentCalibration();prev=key;}
  const img=new Image();img.src='/'+f.image;await img.decode();
  const result=pose.detect(img),raw=result.landmarks?.[0],worldRaw=result.worldLandmarks?.[0];
  let actual:Record<string,number>={},review:string[]=[],accepted=false,fit:Record<string,number>={};
  if(raw?.length&&worldRaw?.length){
   const visibility=[11,12,23,24,25,26].reduce((n,j)=>n+(raw[j]?.visibility??0),0)/6;
   if(visibility>=.35){
    const world=normalizeMediaPipeWorld(worldRaw),skeletal=cal.observe(world,f.sourceTime*1000,raw);
    const snap=computeSnapshot(world,DEFAULT_TASK_PROFILE,undefined,true,{image:raw,skeletal});
    if(snap){accepted=true;
     for(const [k,e] of Object.entries(snap.segmentAngles??{}))if(typeof e==='object'&&e&&'degrees' in e){actual[k]=e.degrees;if(e.review)review.push(k);}
     for(const [k,e] of Object.entries(snap.skeletalQuality?.fit?.angles??{}))if(typeof e==='object'&&e&&'degrees' in e)fit[k]=e.degrees;
    }
   }
  }
  rows.push({...f,actual,review,accepted,fit});
 }
 pose.close();return {dataset:manifest.dataset,subjects:manifest.subjects,trials:manifest.trials,rows};
}
(globalThis as any).evaluate= evaluate;

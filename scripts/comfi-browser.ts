import {FilesetResolver,PoseLandmarker} from '@mediapipe/tasks-vision';
import {computeSnapshot,normalizeMediaPipeWorld,DEFAULT_TASK_PROFILE} from '../client/src/lib/ergo-engine';
import {SegmentCalibration} from '../client/src/lib/skeletal-calibration';
import {measureSegments,measure2DLimbAngles} from '../client/src/lib/segment-kinematics';
import {calibrateSegments,type PoseModel} from '../client/src/lib/landmark-calibration';
export async function evaluate(modelName='pose_landmarker_full.task'){
 const manifest=await (await fetch('/manifest.json')).json();
 const vision=await FilesetResolver.forVisionTasks('/mediapipe/wasm');
 const modelPath=`/mediapipe/models/${modelName}`;
 const pose=await PoseLandmarker.createFromOptions(vision,{baseOptions:{modelAssetPath:modelPath,delegate:'CPU'},runningMode:'IMAGE',numPoses:1,minPoseDetectionConfidence:.3,minPosePresenceConfidence:.3,minTrackingConfidence:.3});
 const rows=[];let prev='',cal=new SegmentCalibration();
 for(const f of manifest.frames){
  const key=f.subject+'-'+f.task+'-'+f.camera;
  if(key!==prev){cal=new SegmentCalibration();prev=key;}
  const img=new Image();img.src='/'+f.image;await img.decode();
  const result=pose.detect(img),raw=result.landmarks?.[0],worldRaw=result.worldLandmarks?.[0];
  let actual:Record<string,number>={},actualRaw:Record<string,number>={},review:string[]=[],accepted=false,fit:Record<string,number>={};
  if(raw?.length&&worldRaw?.length){
   const visibility=[11,12,23,24,25,26].reduce((n,j)=>n+(raw[j]?.visibility??0),0)/6;
   if(visibility>=.35){
    const world=normalizeMediaPipeWorld(worldRaw),skeletal=cal.observe(world,f.sourceTime*1000,raw);
    const snap=computeSnapshot(world,DEFAULT_TASK_PROFILE,undefined,true,{image:raw,skeletal});
    if(snap){accepted=true;
     // segmentAngles = raw geometric evidence (uncalibrated)
     for(const [k,e] of Object.entries(snap.segmentAngles??{}))if(typeof e==='object'&&e&&'degrees' in e){actualRaw[k]=e.degrees;if(e.review)review.push(k);}
     // Apply COMFI calibration for the primary comparison (model-specific coefficients)
     const poseModel:PoseModel=modelName.includes('heavy')?'heavy':'full';
     const calibrated=snap.segmentAngles?calibrateSegments(snap.segmentAngles,poseModel):{};
     for(const [k,e] of Object.entries(calibrated))if(typeof e==='object'&&e&&'degrees' in e)actual[k]=e.degrees;
     // Fall back to raw for angles without calibration
     for(const [k,v] of Object.entries(actualRaw))if(!(k in actual))actual[k]=v;
     // 2D image-plane limb angles for comparison (not used in scoring)
     // Convert NormalizedLandmark[] to Point[] — MediaPipe may use different property names
     const rawPts=raw.map((lm:any)=>({x:lm.x,y:lm.y,z:lm.z??0,visibility:lm.visibility??lm.score??0}));
     const limb2d=measure2DLimbAngles(rawPts);
     for(const [k,e] of Object.entries(limb2d))if(typeof e==='object'&&e&&'degrees' in e)fit[k+'_2d']=e.degrees;
     if(rows.length===0)console.log('2D debug: lm11 vis=',raw[11]?.visibility,'keys=',Object.keys(raw[11]||{}).join(','),'2d entries=',Object.keys(limb2d).length);
     for(const [k,e] of Object.entries(snap.skeletalQuality?.fit?.angles??{}))if(typeof e==='object'&&e&&'degrees' in e)fit[k]=e.degrees;
    }
   }
  }
  rows.push({...f,actual,actualRaw,review,accepted,fit});
 }
 pose.close();return {dataset:manifest.dataset,subjects:manifest.subjects,trials:manifest.trials,model:modelName,rows};
}
(globalThis as any).evaluate= evaluate;

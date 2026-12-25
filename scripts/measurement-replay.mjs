import readline from 'node:readline';
import {measureBody,measureMediaPipeWorld} from '../client/src/lib/measurement-core.ts';
import {calcAngles} from '../client/src/lib/pose2sim-engine.ts';
const names=['leftShoulder','rightShoulder','leftElbow','rightElbow','leftWrist','rightWrist','leftHip','rightHip','leftKnee','rightKnee','leftAnkle','rightAnkle'];
const ids=[11,12,13,14,15,16,23,24,25,26,27,28,29,30,31,32];
for await(const line of readline.createInterface({input:process.stdin})){
 const row=JSON.parse(line);
 const ref=measureBody(Object.fromEntries(names.map((n,i)=>[n,row.reference[i]])),[0,1,0]);
 const lm=Array.from({length:33},()=>({x:NaN,y:NaN,z:NaN,visibility:NaN}));
 row.landmarks.forEach((p,i)=>{if(p&&p.slice(0,3).every(Number.isFinite))lm[ids[i]]={x:p[0],y:p[1],z:p[2],visibility:p[3]??NaN};});
 // Diagnostic camera up assumption, not calibrated gravity.
 const candidate=measureMediaPipeWorld(lm,{gravityUp:[0,1,0]});
 const old=calcAngles(lm,true),j=old.joints;
 const legacy={leftElbow:Math.abs(j.lElbow),rightElbow:Math.abs(j.rElbow),
 leftKnee:Math.abs(j.lKnee),rightKnee:Math.abs(j.rKnee),leftElevation:Math.abs(j.lShoulder),rightElevation:Math.abs(j.rShoulder),
 trunkInclination:old.tf,trunkRotation:old.trunkRot};
 for(const o of [ref,candidate,legacy])if(o.trunkRotation!==null)o.trunkRotation=Math.abs(o.trunkRotation);
 console.log(JSON.stringify({id:row.id,reference:ref,candidate,legacy}));
}

/** Single-camera reconstruction with an inferred root distance, not physical
 * camera calibration. Uses only observed model-derived segment lengths.
 * Preserves image-plane projection and decoded relative depth exactly. */
import type {Decode} from './rtmw3d-backend';
import type {Point3} from './interface';
import type {BoneReference} from './inverse-kinematics';
const MAP:Record<number,number>={11:5,12:6,13:7,14:8,15:9,16:10,23:11,24:12,25:13,26:14,27:15,28:16};
export function reconstructWithBonePrior(joints:Decode[],width:number,height:number,refs:BoneReference[]){
 if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0)return;
 const f=1.12*Math.max(width,height);
 const edges=refs.flatMap(r=>{
  const a=MAP[r.a],b=MAP[r.b];const x=joints[a],y=joints[b];
  return x&&y&&x.score>=.35&&y.score>=.35&&Number.isFinite(r.length)&&r.length>.04&&r.length<1.2?[{a,b,length:r.length}]:[];
 });
 if(edges.length<3)return;
 const point=(j:Decode,root:number):Point3=>[(j.pixel[0]-width/2)*(root+j.depth)/f,(j.pixel[1]-height/2)*(root+j.depth)/f,j.depth];
 const cost=(root:number)=>{
  if(joints.some(j=>j.score>=.35&&root+j.depth<=.1))return Infinity;
  return edges.reduce((sum,r)=>{
   const a=point(joints[r.a],root),b=point(joints[r.b],root);
   const residual=Math.abs(Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])-r.length)/r.length;
   return sum+(residual<=.2?residual*residual:.4*residual-.04);
  },0)/edges.length;
 };
 // Deterministic bounded search; no reference-angle labels or fitted coefficients.
 let root=NaN,best=Infinity;
 for(let d=1.25;d<=10;d+=.1){const c=cost(d);if(c<best){best=c;root=d;}}
 if(!Number.isFinite(root))return;
 const initial=root;
 for(let d=Math.max(1.25,initial-.1);d<=Math.min(10,initial+.1);d+=.01){const c=cost(d);if(c<best){best=c;root=d;}}
 return {points:joints.map(j=>point(j,root)),rootDistance:root,loss:best,edges:edges.length};
}

import {describe,it,expect} from 'vitest';
import {estimateBoneReferences,refineSkeleton,flexionDegrees,distance} from '../pose/inverse-kinematics';
import {reconstructWithBonePrior} from '../pose/camera-reconstruction';
import {TemporalOptimizer} from '../pose/temporal-optimizer';
import {fuseAngles} from '../pose/adaptive-model-fusion';
import type {Landmark} from '../pose/interface';
const p=(x:number,y:number,z=0):Landmark=>({x,y,z,visibility:.9});
const missing=():Landmark=>({x:NaN,y:NaN,z:NaN,visibility:0});
describe('experimental refinement',()=>{
 it('straight limb is zero flexion',()=>{expect(flexionDegrees(p(0,0),p(1,0),p(2,0))).toBe(0);expect(flexionDegrees(p(0,0),p(1,0),p(1,1))).toBe(90);});
 it('learns same-trial lengths and reduces residual without manufacturing missing points',()=>{
  const a=Array.from({length:33},missing);a[11]=p(0,0);a[13]=p(.3,0);a[15]=p(.6,0);
  const refs=estimateBoneReferences([a,a,a,a]);expect(refs.length).toBe(2);
  const noisy=a.map(x=>({...x}));noisy[13]=p(.38,.02);const fit=refineSkeleton(noisy,refs);
  expect(fit.applied).toBe(true);expect(fit.after).toBeLessThan(fit.before);
  expect(fit.maxDisplacement).toBeLessThanOrEqual(.080001);expect(fit.points[12].visibility).toBe(0);expect(Number.isNaN(fit.points[12].x)).toBe(true);
  expect(distance(a[11],a[13])).toBeCloseTo(.3);
 });
 it('recovers a known synthetic camera root with metric segment priors',()=>{
  const joints=Array.from({length:133},()=>({pixel:[500,400] as [number,number],depth:0,score:.9}));
  joints[5].pixel=[500,400];joints[7].pixel=[612,400];joints[9].pixel=[724,400];joints[6].pixel=[500,288];
  const refs=[[11,13],[13,15],[11,12]].map(([a,b])=>({a,b,length:.4,samples:4,relativeMad:0}));
  const r=reconstructWithBonePrior(joints,1000,800,refs);
  expect(r?.rootDistance).toBeCloseTo(4,1);expect(r?.loss).toBeLessThan(.0001);
  expect(reconstructWithBonePrior(joints,1000,800,refs.slice(0,2))).toBeUndefined();
 });
 it('resets after missing frames and gaps rather than propagating NaN or stale measurements',()=>{
  const f=new TemporalOptimizer();expect(f.optimize([p(0,0)],0)[0].x).toBe(0);
  expect(f.optimize([p(1,0)],25)[0].x).toBeGreaterThan(0);
  expect(f.optimize([missing()],50)[0].visibility).toBe(0);
  expect(f.optimize([p(2,0)],75)[0].x).toBe(2);
  expect(f.optimize([p(3,0)],500)[0].x).toBe(3);
 });
 it('fuses signed angles across wrap and falls back without adding missing joints',()=>{
  const e=(degrees:number)=>({degrees,visibility:.9,review:false,reason:''});
  const r=fuseAngles({leftUpper:e(179),leftElbow:e(40)},{leftUpper:e(-179)},'mean');
  expect(Math.abs(r.leftUpper!.degrees)).toBe(180);expect(r.leftElbow!.degrees).toBe(40);expect(r.rightElbow).toBeUndefined();
 });
});

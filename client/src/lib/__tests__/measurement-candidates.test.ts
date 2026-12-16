import {describe,it,expect} from 'vitest';
import {combine,imageMetric,alternatives} from '../measurement-candidates';
const p=(d:number,v=1)=>({degrees:d,visibility:v,review:false,reason:'test'});
describe('experimental measurement candidates',()=>{
 it('keeps valid full-model coverage when heavy misses a joint',()=>{
  const q=combine({rightElbow:p(65)},{},'preferred');
  expect(q.rightElbow?.degrees).toBe(65);expect(q.rightElbow?.review).toBe(true);
 });
 it('predeclared preferred model is heavy for elbow and trunk, full for knee',()=>{
  const q=combine({leftElbow:p(45),trunkPitch:p(20),leftKnee:p(50)},{leftElbow:p(75),trunkPitch:p(30),leftKnee:p(80)},'preferred');
  expect(q.leftElbow?.degrees).toBe(75);expect(q.trunkPitch?.degrees).toBe(30);expect(q.leftKnee?.degrees).toBe(50);
 });
 it('agreement gate counts missing and conflicting measurements rather than fabricating results',()=>{
  const q=combine({leftElbow:p(40),rightElbow:p(50)},{leftElbow:p(65)},'agreement');
  expect(q.leftElbow).toBeUndefined();expect(q.rightElbow).toBeUndefined();
 });
 it('handles angular wrap in signed shoulder orientation',()=>{
  const q=combine({leftUpper:p(175)},{leftUpper:p(-175)},'weighted');
  expect(Math.abs(q.leftUpper!.degrees)).toBeCloseTo(180);
 });
 it('refuses an unsupported aspect or scale',()=>{
  const x=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:1}));
  expect(imageMetric(x,x,0,'image')).toBeUndefined();expect(imageMetric(x,x,16/9,'world')).toBeUndefined();
 });
 it('recovers isotropic coordinates from aspect-distorted image coordinates on ideal geometry',()=>{
  const w=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:1}));
  for(const [i,x,y,z] of [[11,-.2,-.5,0],[12,.2,-.5,0],[23,-.2,0,0],[24,.2,0,0],[13,-.2,-.2,0],[15,-.2,-.2,-.25],[14,.2,-.2,0],[16,.2,-.2,-.25],[25,-.2,.4,0],[26,.2,.4,0],[27,-.2,.8,0],[28,.2,.8,0]])w[i]={x,y,z,visibility:1};
  const aspect=16/9,raw=w.map(v=>({...v,x:.5+v.x/2,y:.4+v.y*aspect/2,z:v.z/2}));
  const q=alternatives(raw,w,aspect,'full');
  for(const key of ['leftElbow','rightElbow','leftKnee','trunkPitch','leftUpper'] as const){expect(q.image[key]?.degrees).toBeCloseTo(q.base[key]!.degrees,5);expect(q.hybrid[key]?.degrees).toBeCloseTo(q.base[key]!.degrees,5);}
 });
});

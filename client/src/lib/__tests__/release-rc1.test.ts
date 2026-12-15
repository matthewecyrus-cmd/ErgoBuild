import {describe,it,expect} from 'vitest';
import {summarizeExposure} from '../exposure-summary';
import {sampleCount,sampleTime} from '../video-sampling';
import {normalizeMediaPipeWorld,type ErgoSnapshot} from '../ergo-engine';
const s=(i:number,r:number,b:number)=>({sampleIndex:i,rula:{score:r},reba:{score:b}} as ErgoSnapshot);
describe('RC1 source-time analysis',()=>{
 it.each([3,6,10])('covers exact duration at %s Hz',rate=>{
  expect(sampleCount(1.25,rate)).toBe(Math.ceil(1.25*rate));
  const i=sampleCount(1.25,rate)-1;
  expect(sampleTime(i,1.25,rate)).toBeCloseTo((i/rate+1.25)/2);
 });
 it('counts missing buckets and prevents false continuous high exposure',()=>{
  const q=summarizeExposure([s(0,6,8),s(1,6,8),s(3,6,8),s(3,6,8),s(4,2,1)],2,3);
  expect(q.observedSec).toBeCloseTo(4/3);expect(q.unobservedSec).toBeCloseTo(2/3);
  expect(q.highCandidateSec).toBeCloseTo(1);expect(q.longestHighSec).toBeCloseTo(2/3);
  expect(q.rulaBands[2]).toBeCloseTo(1);expect(q.rebaBands[0]).toBeCloseTo(1/3);
 });
 it('handles final partial bucket and no observations',()=>{
  expect(summarizeExposure([s(3,5,3)],1.1,3).observedSec).toBeCloseTo(.1);
  expect(summarizeExposure([],2,6).unobservedSec).toBe(2);
 });
 it('corrects a measured image roll before yaw normalization',()=>{
  const p=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:1}));
  p[23].x=-.2;p[24].x=.2;p[11].x=-.2;p[12].x=.2;p[11].y=-.5;p[12].y=-.5;
  const a=20*Math.PI/180;
  const rolled=p.map(v=>({...v,x:v.x*Math.cos(a)-v.y*Math.sin(a),y:v.x*Math.sin(a)+v.y*Math.cos(a)}));
  const baseline=normalizeMediaPipeWorld(p),q=normalizeMediaPipeWorld(rolled,20);
  q.forEach((v,i)=>{expect(v.x).toBeCloseTo(baseline[i].x);expect(v.y).toBeCloseTo(baseline[i].y);expect(v.z).toBeCloseTo(baseline[i].z);});
 });
});

import {describe,it,expect} from 'vitest';
import {rulaA,rulaB,rulaC,rebaA,rebaB,rebaC,scoreRula,scoreReba,rulaPosture,rebaPosture,rulaForce,rebaForce,rulaMuscle,rebaActivity,revisedStrainIndex,type ObservedPosture} from '../worksheet-scoring';

// Independently transcribed row fixtures from original journal scans and Cornell
// RULA Table C. Each assertion addresses a single cell, not an engine-generated golden.
const ra=['12222333','22223333','23333344','23333444','33333444','34444455','33444455','34444455','44444555','44444555','44444555','44455566','55555667','56666777','66677778','77777889','88888999','99999999'];
const rb=['132334556677','232345556777','333445566777','555667777788','777778888888','888888899999'];
const rc=['1233455','2234455','3334456','3334566','4445677','4456677','5566777','5567777'];
const ea=['123412343356','234534564567','245645675678','356756786789','467867897899'];
const eb=['122123','123234','345455','455567','678788','788899'];
const ec=['1,1,1,2,3,3,4,5,6,7,7,7','1,2,2,3,4,4,5,6,6,7,7,8','2,3,3,3,4,5,6,7,7,8,8,8','3,4,4,4,5,6,7,8,8,9,9,9','4,4,4,5,6,7,8,8,9,9,9,9','6,6,6,7,8,8,9,9,10,10,10,10','7,7,7,8,9,9,9,10,10,11,11,11','8,8,8,9,10,10,10,10,10,11,11,11','9,9,9,10,10,10,11,11,11,12,12,12','10,10,10,11,11,11,11,12,12,12,12,12','11,11,11,11,12,12,12,12,12,12,12,12','12,12,12,12,12,12,12,12,12,12,12,12'];
const cells=(rows:string[],delim='')=>rows.flatMap((r,i)=>r.split(delim).map((v,j)=>({row:i,col:j,expected:Number(v)})));
describe('Original worksheet cells',()=>{
 it.each(cells(ra))('RULA A $row/$col',({row,col,expected})=>expect(rulaA(1+Math.floor(row/3),1+row%3,1+Math.floor(col/2),1+col%2)).toBe(expected));
 it.each(cells(rb))('RULA B $row/$col',({row,col,expected})=>expect(rulaB(row+1,1+Math.floor(col/2),1+col%2)).toBe(expected));
 it.each(cells(rc))('RULA C $row/$col',({row,col,expected})=>expect(rulaC(row+1,col+1)).toBe(expected));
 it.each(cells(ea))('REBA A $row/$col',({row,col,expected})=>expect(rebaA(row+1,1+Math.floor(col/4),1+col%4)).toBe(expected));
 it.each(cells(eb))('REBA B $row/$col',({row,col,expected})=>expect(rebaB(row+1,1+Math.floor(col/3),1+col%3)).toBe(expected));
 it.each(cells(ec,','))('REBA C $row/$col',({row,col,expected})=>expect(rebaC(row+1,col+1)).toBe(expected));
});
const neutral:ObservedPosture={upper:0,elbow:90,wrist:0,neck:0,trunk:0,knee:0,shoulderRaised:false,armAbducted:false,armRotated:false,armSupported:false,gravityAssisted:false,forearmAcrossOrOutside:false,wristDeviated:false,wristTwisted:false,wristEndRange:false,neckTwisted:false,neckSideBent:false,trunkTwisted:false,trunkSideBent:false,seated:false,trunkSupported:false,legsBalanced:true};
describe('Posture and exposure rules',()=>{
 it('original REBA physiotherapist example p.203–205 scores 11',()=>{
  const r=scoreReba({ua:3,la:2,wr:1,nk:2,tr:5,lg:3,force:0,coupling:1,activity:1});
  expect([r.postureScoreA,r.postureScoreB,r.scoreA,r.scoreB,r.fs]).toEqual([8,4,8,5,11]);
 });
 it('neutral worksheet and maximum modifiers',()=>{
  expect(scoreRula({...rulaPosture(neutral),muscleA:0,muscleB:0,forceA:0,forceB:0}).fs).toBe(1);
  expect(scoreReba({...rebaPosture(neutral),force:0,coupling:0,activity:0}).fs).toBe(1);
  expect(scoreRula({ua:6,la:3,wr:4,tw:2,nk:6,tr:6,lg:2,muscleA:1,muscleB:1,forceA:3,forceB:3}).fs).toBe(7);
  expect(scoreReba({ua:6,la:2,wr:3,nk:3,tr:5,lg:4,force:3,coupling:3,activity:3}).fs).toBe(15);
 });
 it('RULA increments twice for simultaneous trunk/neck twist and bend; REBA increments once',()=>{
  const p={...neutral,trunk:35,neck:15,trunkTwisted:true,trunkSideBent:true,neckTwisted:true,neckSideBent:true};
  expect(rulaPosture(p)).toMatchObject({tr:5,nk:4});expect(rebaPosture(p)).toMatchObject({tr:4,nk:2});
 });
 it('separates extension, support and rotation',()=>{
  const p={...neutral,upper:-35,trunk:-35,neck:-10,armSupported:true,armRotated:true,wristEndRange:true,wristTwisted:true};
  expect(rulaPosture(p)).toMatchObject({ua:1,nk:4,tw:2});
  expect(rebaPosture(p)).toMatchObject({ua:2,nk:2,tr:3,wr:2});
 });
 it('does not penalize sitting knee flexion as squatting',()=>{
  expect(rebaPosture({...neutral,knee:100,seated:true}).lg).toBe(1);
  expect(rebaPosture({...neutral,knee:100}).lg).toBe(3);
  expect(rulaPosture({...neutral,seated:true,trunk:15,trunkSupported:true}).tr).toBe(1);
 });
 it.each([[0,0],[1.9,0],[2,1],[5,1],[10,1],[10.1,2]])('RULA intermittent %s kg', (kg,expected)=>expect(rulaForce(kg,'intermittent',false)).toBe(expected));
 it('load mode and shock are not the same as REBA load',()=>{
  expect(rulaForce(8,'static-or-repeated',false)).toBe(2);
  expect(rulaForce(12,'static-or-repeated',false)).toBe(3);
  expect(rulaForce(0,'intermittent',true)).toBe(3);
  expect([rebaForce(4.9,false),rebaForce(5,false),rebaForce(10,false),rebaForce(10.1,true)]).toEqual([0,1,1,3]);
 });
 it('actual static posture duration, not shift duration',()=>{
  expect(rulaMuscle(60,4)).toBe(0);expect(rulaMuscle(60.1,0)).toBe(1);
  expect(rebaActivity(61,5,true)).toBe(3);
  expect(rebaActivity(60,4,false)).toBe(0);
 });
 it('rejects invalid lookup inputs rather than silently clamping',()=>{
  expect(()=>rulaA(0,1,1,1)).toThrow();expect(()=>rebaC(1,NaN)).toThrow();expect(()=>rebaForce(-1,false)).toThrow();
 });
});
describe('2017 RSI equations',()=>{
 const x={intensity:.2,effortsPerMinute:4,secondsPerEffort:2,wristFlexion:0,hoursPerDay:1};
 it('matches hand-calculated neutral example',()=>{
  const r=revisedStrainIndex(x);expect(r.IM).toBeCloseTo(2.616,10);expect(r.EM).toBeCloseTo(1.1,10);expect(r.DM).toBeCloseTo(1.07,10);expect(r.HM).toBeCloseTo(.519,10);expect(r.PM).toBe(1);expect(r.score).toBeCloseTo(1.5980176080,5);
 });
 it('distinguishes flexion and extension and retains values >100',()=>{
  expect(revisedStrainIndex({...x,wristFlexion:-30}).PM).toBe(1);
  expect(revisedStrainIndex({...x,wristFlexion:-60}).PM).toBeCloseTo(1.252);
  expect(revisedStrainIndex({...x,wristFlexion:30}).PM).toBeGreaterThan(1);
  expect(revisedStrainIndex({intensity:1,effortsPerMinute:60,secondsPerEffort:1,wristFlexion:60,hoursPerDay:8}).score).toBeGreaterThan(100);
 });
 it('uses high effort, long effort and brief daily exposure branches',()=>{
  expect(revisedStrainIndex({...x,intensity:1}).IM).toBeCloseTo(25.61);
  expect(revisedStrainIndex({...x,effortsPerMinute:100,secondsPerEffort:.5}).EM).toBeCloseTo(27.78090995,3);
  expect(revisedStrainIndex({...x,effortsPerMinute:.5,secondsPerEffort:90}).DM).toBeCloseTo(26.82135138,3);
  expect(revisedStrainIndex({...x,hoursPerDay:.05}).HM).toBe(.2);
 });
 it('rejects missing, nonfinite and impossible effort inputs',()=>{
  for(const patch of [{intensity:0},{intensity:NaN},{intensity:1.1},{secondsPerEffort:16},{hoursPerDay:0}])expect(()=>revisedStrainIndex({...x,...patch})).toThrow();
 });
});

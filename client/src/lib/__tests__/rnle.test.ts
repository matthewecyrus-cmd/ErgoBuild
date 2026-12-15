import {describe,it,expect} from 'vitest';
import {calculateLift,classifyDuration,frequencyMultiplier,averageLiftFrequency,type LiftInputs,type Duration} from '../rnle';
import {calcNIOSH,DEFAULT_TASK_PROFILE} from '../ergo-engine';
import {hasMeasuredRnle,hasRevisedRsi} from '../report-evidence';
import type {SessionRecord} from '../ergo-engine';

// DHHS publication 94-110 (rev. 2021), Table 5, p.15.
// Row fixtures independently listed here in table order.
const cells=[
 [.2,100,100,95,95,85,85],[.5,97,97,92,92,81,81],
 [1,94,94,88,88,75,75],[2,91,91,84,84,65,65],
 [3,88,88,79,79,55,55],[4,84,84,72,72,45,45],
 [5,80,80,60,60,35,35],[6,75,75,50,50,27,27],
 [7,70,70,42,42,22,22],[8,60,60,35,35,18,18],
 [9,52,52,30,30,0,15],[10,45,45,26,26,0,13],
 [11,41,41,0,23,0,0],[12,37,37,0,21,0,0],
 [13,0,34,0,0,0,0],[14,0,31,0,0,0,0],
 [15,0,28,0,0,0,0],[16,0,0,0,0,0,0]
];
const durations:Duration[]=['short','moderate','long'];
describe('NIOSH Table 5',()=>{
 it.each(cells.flatMap(([f,...row])=>row.map((n,col)=>({f,d:durations[Math.floor(col/2)],height:col%2?75:74.99,n}))))('FM $f $d $height = $n%',({f,d,height,n})=>expect(frequencyMultiplier(f,d,height)).toBeCloseTo(n/100,10));
 it('interpolates only inside the positive table domain',()=>{
  expect(frequencyMultiplier(5.5,'short',75)).toBeCloseTo(.775);
  expect(frequencyMultiplier(.35,'moderate',50)).toBeCloseTo(.935);
  expect(frequencyMultiplier(12.01,'short',74)).toBe(0);
  expect(frequencyMultiplier(10.01,'moderate',50)).toBe(0);
  expect(frequencyMultiplier(8.01,'long',50)).toBe(0);
  expect(frequencyMultiplier(10.01,'long',75)).toBe(0);
  expect(frequencyMultiplier(.01,'short',75)).toBe(1);
 });
 it('rejects nonpositive and nonfinite frequency',()=>{
  for(const f of [0,-1,NaN,Infinity])expect(()=>frequencyMultiplier(f,'short',75)).toThrow();
 });
 it('uses special 15-minute intermittent averaging, not generic task rate',()=>{
  expect(averageLiftFrequency(80,10)).toBeCloseTo(80/15);
  expect(()=>averageLiftFrequency(80,16)).toThrow();
  expect(()=>averageLiftFrequency(80,4)).toThrow();
 });
});
describe('work/recovery classification — 2021 corrected recovery ratio',()=>{
 it.each([
 {p:[{workMinutes:30,recoveryMinutes:10},{workMinutes:45}],duration:'moderate',max:75},
 {p:[{workMinutes:30,recoveryMinutes:30},{workMinutes:45}],duration:'short',max:45},
 {p:[{workMinutes:120,recoveryMinutes:36},{workMinutes:60}],duration:'moderate',max:120},
 {p:[{workMinutes:120,recoveryMinutes:35.99},{workMinutes:60}],duration:'long',max:180},
 {p:[{workMinutes:60}],duration:'short',max:60},
 {p:[{workMinutes:60.01}],duration:'moderate',max:60.01},
 {p:[{workMinutes:120.01}],duration:'long',max:120.01},
 {p:[{workMinutes:480}],duration:'long',max:480}
 ])('duration $duration max $max',({p,duration,max})=>expect(classifyDuration(p)).toMatchObject({duration,maxBlock:max}));
 it.each([[],[{workMinutes:0}],[{workMinutes:481}],[{workMinutes:300,recoveryMinutes:300},{workMinutes:181}],[{workMinutes:30},{workMinutes:30}],[{workMinutes:30,recoveryMinutes:-1}]].map(p=>({p})))('rejects missing or invalid schedules %#',({p})=>expect(()=>classifyDuration(p)).toThrow());
});
const baseline:LiftInputs={applicability:'confirmed',significantControl:false,loadKg:10,origin:{horizontalCm:25,verticalCm:75,asymmetryDeg:0},destination:{verticalCm:100},coupling:'good',frequency:.2,periods:[{workMinutes:45}],standardRestConfirmed:true};
describe('RNLE independent calculator and scope gates',()=>{
 it('ideal metric inputs: 23 kg load constant and exact unrounded LI',()=>{
  const r=calculateLift(baseline);
  expect(r.status).toBe('ok');
  if(r.status!=='ok')throw Error(r.reason);
  expect(r.RWL).toBe(23);expect(r.LI).toBe(10/23);
 });
 it('NIOSH manual Example 4 package inspection, metric conversions, Figure 14',()=>{
  const r=calculateLift({...baseline,loadKg:26*.45359237,significantControl:true,origin:{horizontalCm:10*2.54,verticalCm:22*2.54,asymmetryDeg:0},destination:{horizontalCm:20*2.54,verticalCm:59*2.54,asymmetryDeg:0},coupling:'fair',frequency:3});
  if(r.status!=='ok')throw Error(r.reason);
  expect(r.limiting).toBe('destination');
  expect(r.origin.LI).toBeCloseTo(.76,1);
  // The published US worksheet rounds multipliers before multiplying and uses 51 lb.
  // Verify its published answer independently, then the exact metric answer.
  expect(Math.round(26/(51*.50*.78*.87*.88)*10)/10).toBe(1.7);
  const exactMetric=26*.45359237/(23*(25/50.8)*(1-.003*(149.86-75))*(.82+4.5/93.98)*.88);
  expect(r.destination?.LI).toBeCloseTo(exactMetric,10);
  expect(r.destination?.LI).toBeCloseTo(1.75936,4);
  expect(r.origin.CM).toBe(.95);expect(r.destination?.CM).toBe(1);
 });
 it('uses worst required endpoint and same origin-based FM for both',()=>{
  const r=calculateLift({...baseline,significantControl:true,origin:{horizontalCm:25,verticalCm:50,asymmetryDeg:0},destination:{horizontalCm:60,verticalCm:100,asymmetryDeg:60},frequency:12,coupling:'fair'});
  if(r.status!=='ok')throw Error(r.reason);
  expect(r.origin.FM).toBe(.37);expect(r.destination?.FM).toBe(.37);
  expect(r.destination?.AM).toBeCloseTo(.808);expect(r.limiting).toBe('destination');
  expect(r.LI).toBe(r.destination?.LI);
 });
 it('does not require destination reach unless significant control applies',()=>{
  expect(calculateLift(baseline).status).toBe('ok');
  expect(calculateLift({...baseline,significantControl:true}).status).toBe('missing');
  expect(calculateLift({...baseline,significantControl:undefined}).status).toBe('missing');
 });
 it('blocks unsupported activities and generic defaults',()=>{
  expect(calculateLift(undefined).status).toBe('missing');
  expect(calculateLift({...baseline,applicability:undefined}).status).toBe('missing');
  expect(calculateLift({...baseline,applicability:'excluded'}).status).toBe('excluded');
  expect(calcNIOSH({...DEFAULT_TASK_PROFILE,loadWeight:20,repRate:10},1).notApplicable).toBe(true);
  expect(calcNIOSH({...DEFAULT_TASK_PROFILE,rnle:baseline},1).score).toBeCloseTo(10/23,10);
  expect(calcNIOSH({...DEFAULT_TASK_PROFILE,seatedSupport:true,rnle:baseline},1).notApplicable).toBe(true);
 });
 it('separates out-of-scope, unknown inputs and zero RWL',()=>{
  expect(calculateLift({...baseline,frequency:16}).status).toBe('outside-limits');
  const z=calcNIOSH({...DEFAULT_TASK_PROFILE,rnle:{...baseline,frequency:16}},1);
  expect(z.notApplicable).toBe(true);expect(z.riskLevel).toBe('very-high');expect(z.components.RWL).toBe(0);
  expect(calculateLift({...baseline,loadKg:NaN}).status).toBe('missing');
  expect(calculateLift({...baseline,frequency:0}).status).toBe('invalid');
  expect(calculateLift({...baseline,peakFrequency:16}).status).toBe('excluded');
  expect(calculateLift({...baseline,periods:[{workMinutes:180}],standardRestConfirmed:false}).status).toBe('missing');
 });
 it('preserves unrounded threshold at LI 1 and missing inputs',()=>{
  for(const [load,expected] of [[23,'low'],[23.001,'medium']] as const){
   const r=calcNIOSH({...DEFAULT_TASK_PROFILE,rnle:{...baseline,loadKg:load}},1);expect(r.riskLevel).toBe(expected);
  }
 });
 it('cannot reinterpret old NIOSH or RSI session records as current scores',()=>{
  const sample={avgNiosh:.8,avgRsi:2,snapshots:[{niosh:{components:{originRWL:20}},rsi:{components:{IM:2}}}]} as unknown as SessionRecord;
  expect(hasMeasuredRnle({...sample,analysisVersion:'field-qa-v5'})).toBe(false);
  expect(hasMeasuredRnle({...sample,analysisVersion:'field-qa-v6'})).toBe(true);
  expect(hasRevisedRsi({...sample,analysisVersion:'field-qa-v6'})).toBe(true);
 });
});

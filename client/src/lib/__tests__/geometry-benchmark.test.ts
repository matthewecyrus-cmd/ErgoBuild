import {describe,it,expect} from 'vitest';
import {benchmarkGeometry,type BenchmarkInput,type ReferenceFrame} from '../geometry-benchmark';
function frame(id:string,group:string,expected:number,occluded=false):ReferenceFrame{
 const p=Array.from({length:33},()=>({x:0,y:0,z:0,visibility:0}));
 for(const [i,x,y,z] of [[11,-.2,1.5,0],[12,.2,1.5,0],[23,-.2,1,0],[24,.2,1,0],[13,-.2,1.2,0],[15,-.2,.9,0]])p[i]={x,y,z,visibility:1};
 if(occluded)p[13].visibility=0;
 return {id,group,landmarks:p,expected:{leftElbow:expected}};
}
const input:BenchmarkInput={schema:'ergokit-segment-reference-v1',provenance:'synthetic',frames:[frame('1','side',5),frame('2','side',15),frame('3','occluded',20,true)]};
describe('independent geometry benchmark',()=>{
 it('computes accuracy only on estimated references and explicitly reports missing coverage',()=>{
  const r=benchmarkGeometry(input),m=r.metrics[0];expect(m.angle).toBe('leftElbow');expect(m.references).toBe(3);expect(m.estimated).toBe(2);expect(m.missing).toBe(1);
  expect(m.coverage).toBeCloseTo(2/3);expect(m.mae).toBe(10);expect(m.bias).toBe(-10);expect(m.rmse).toBeCloseTo(Math.sqrt(125));expect(m.p90).toBe(15);expect(m.within10).toBe(.5);
  expect(r.groups[1].metrics[0]).toMatchObject({coverage:0,mae:null,rmse:null,missing:1});expect(r.provenance).toBe('synthetic');
 });
 it('rejects duplicate, non-finite and unknown reference records',()=>{
  expect(()=>benchmarkGeometry({...input,frames:[input.frames[0],input.frames[0]]})).toThrow();
  expect(()=>benchmarkGeometry({...input,frames:[frame('x','side',NaN)]})).toThrow();
  expect(()=>benchmarkGeometry({...input,frames:[{...input.frames[0],expected:{nonsense:2} as any}]})).toThrow();
 });
 it('retains low-visibility estimates as reviewable, not verified',()=>{
  const f=frame('1','side',0);f.landmarks[13].visibility=.5;
  expect(benchmarkGeometry({...input,frames:[f]}).metrics[0]).toMatchObject({review:1,estimated:1,mae:0});
 });
});

import {describe,it,expect} from 'vitest';
import {smoothMotion,reconstructMotion,type MotionFrame} from '../pose/motion-reconstruction';
describe('continuous motion reconstruction',()=>{
 it('retains actual nonlinear movement between 3D anchors',()=>{
  const r:MotionFrame[]=Array.from({length:11},(_,i)=>({t:i/10,angles:{leftElbow:20+40*Math.sin(i*Math.PI/10)}}));
  r[0].anchor={leftElbow:30};r[10].anchor={leftElbow:30};
  const p=reconstructMotion(r);expect(p[0].leftElbow).toBe(30);expect(p[5].leftElbow).toBeCloseTo(70);expect(p[10].leftElbow).toBe(30);
 });
 it('interpolates residual drift instead of holding pose',()=>{
  const r:MotionFrame[]=Array.from({length:11},(_,i)=>({t:i/10,angles:{leftKnee:20+i}}));r[0].anchor={leftKnee:30};r[10].anchor={leftKnee:50};
  expect(reconstructMotion(r)[5].leftKnee).toBeCloseTo(40);
 });
 it('does not bridge long missing anchors, discontinuities or fabricate center angles',()=>{
  const r:MotionFrame[]=[{t:0,angles:{leftElbow:10},anchor:{leftElbow:20}},{t:.1,angles:{leftElbow:11}},{t:.2,angles:{}},{t:2,angles:{leftElbow:10},anchor:{leftElbow:20}}];
  const p=reconstructMotion(r);expect(p[1].leftElbow).toBe(11);expect(p[2].leftElbow).toBeUndefined();expect(smoothMotion(r)[2].leftElbow).toBeUndefined();
 });
 it('preserves constant velocity and signed wrapping',()=>{
  const r:MotionFrame[]=Array.from({length:11},(_,i)=>({t:i/10,angles:{leftUpper:((170+i*4+180)%360)-180,leftElbow:20+i*3}}));
  const p=smoothMotion(r);expect(p[5].leftUpper).toBeCloseTo(-170);expect(p[5].leftElbow).toBeCloseTo(35);
 });
 it('rejects invalid time order',()=>expect(()=>smoothMotion([{t:1,angles:{}},{t:0,angles:{}}])).toThrow());
});

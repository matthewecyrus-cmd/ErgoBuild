import {describe,it,expect} from 'vitest';
import {fuseDirectional,shouldAnchor} from '../pose/bidirectional-motion';
describe('directional trajectory ablation',()=>{
 it('preserves missing data',()=>expect(fuseDirectional([{},{}]).angles).toEqual({}));
 it('rejects a discordant third direction',()=>{
  const p=(degrees:number)=>({leftElbow:{degrees,visibility:.9}});
  const f=fuseDirectional([p(20),p(24),p(120)]);
  expect(f.angles.leftElbow).toBeCloseTo(22);
  expect(f.count.leftElbow).toBe(2);expect(f.disagreement.leftElbow).toBe(100);
 });
 it('respects signed wraparound',()=>{
  const f=fuseDirectional([{leftUpper:{degrees:179,visibility:.8}},{leftUpper:{degrees:-179,visibility:.8}}]);
  expect(Math.abs(f.angles.leftUpper)).toBeCloseTo(180);
 });
 it('does not synthesize invisible landmarks',()=>expect(fuseDirectional([{rightElbow:{degrees:52,visibility:.2}}]).angles.rightElbow).toBeUndefined());
 it('increases anchors without frame-to-frame triggering',()=>{
  const f=fuseDirectional([{}]);
  expect(shouldAnchor(5,4,100,f)).toBe(true);
  expect(shouldAnchor(6,5,100,f)).toBe(false);
  expect(shouldAnchor(8,5,100,f)).toBe(true);
 });
});

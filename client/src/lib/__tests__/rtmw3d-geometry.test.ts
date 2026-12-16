import {describe,it,expect} from 'vitest';
import {cropFor,decodeSimCC,reconstruct,Z_RANGE} from '../pose/rtmw3d-backend';
import {mapRtmw3dToMediaPipeStyle} from '../pose/interface';
describe('RTMW3D geometry contract',()=>{
 it('expands crop symmetrically and preserves aspect',()=>{const b=cropFor({originX:10,originY:20,width:100,height:200});expect(b.w/b.h).toBeCloseTo(.75);expect(b.x+b.w/2).toBe(60);expect(b.y+b.h/2).toBe(120);});
 it('decodes named axis distributions without mixing pixels and metres',()=>{
  const tensor=(n:number,i:number)=>{const data=new Float32Array(133*n);for(let j=0;j<133;j++)data[j*n+i]=.9;return {dims:[1,133,n],data};};
  const c={x:10,y:20,w:288,h:384};const p=decodeSimCC(tensor(576,288),tensor(768,384),tensor(576,432),c);
  expect(p[0].pixel).toEqual([154,212]);expect(p[0].depth).toBeCloseTo(Z_RANGE/2);
  expect(reconstruct(p,c,308,424,'pinhole')[0]).toEqual([0,0,p[0].depth]);
  expect(()=>decodeSimCC(tensor(576,1),tensor(576,1),tensor(576,1),c)).toThrow();
 });
 it('centres hips, preserves camera-axis direction, rejects unsupported points',()=>{
  const p=Array.from({length:133},()=>[0,0,0] as [number,number,number]);p[11]=[-.2,1,.1];p[12]=[.2,1,.1];p[5]=[-.2,.5,.1];
  const m=mapRtmw3dToMediaPipeStyle(p,Array(133).fill(.8));expect(m[11].y).toBe(-.5);expect(m[23].x).toBe(-.2);expect(m[24].z).toBe(0);expect(m[9].visibility).toBe(0);expect(Number.isNaN(m[9].x)).toBe(true);
 });
});

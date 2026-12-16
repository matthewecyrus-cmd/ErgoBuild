import {describe,it,expect} from 'vitest';
import {correctionFeatures,evaluateExperimentalCorrection,LEARNED_SOURCES,type ExperimentalBundle} from '../pose/learned-correction';
const bundle:ExperimentalBundle={schema:1,status:'experimental-development-only',subjects:['example'],sources:[...LEARNED_SOURCES],models:{affine:{leftElbow:[10,0],leftUpper:[15,0]},multimodel:{}}};
describe('experimental residual correction',()=>{
 it('uses an actual 3D anchor and refuses missing measurements',()=>{
  expect(correctionFeatures({full_planar:{leftElbow:20}},'leftElbow','affine')).toBeUndefined();
  expect(evaluateExperimentalCorrection(bundle,{},'leftElbow','affine')).toBeUndefined();
 });
 it('uses deterministic backend fallback and signed-angle wrapping',()=>{
  expect(evaluateExperimentalCorrection(bundle,{heavy_base:{leftElbow:30}},'leftElbow','affine')).toBe(40);
  expect(evaluateExperimentalCorrection(bundle,{rtmw3d_posecrop_pinhole:{leftUpper:175}},'leftUpper','affine')).toBe(-170);
 });
 it('preserves bounded unsigned angles',()=>expect(evaluateExperimentalCorrection(bundle,{full_base:{leftElbow:178}},'leftElbow','affine')).toBe(180));
 it('encodes missingness separately from zero disagreement',()=>{
  const x=correctionFeatures({full_base:{leftElbow:90}},'leftElbow','multimodel')!;
  expect(x.features.length).toBe(19);expect(x.features.slice(5,9)).toEqual([0,0,0,1]);
 });
 it('rejects malformed weights and source order',()=>{
  expect(()=>evaluateExperimentalCorrection({...bundle,sources:[]},{full_base:{leftElbow:10}},'leftElbow','affine')).toThrow();
  expect(()=>evaluateExperimentalCorrection({...bundle,models:{affine:{leftElbow:[1]},multimodel:{}}},{full_base:{leftElbow:10}},'leftElbow','affine')).toThrow();
 });
});

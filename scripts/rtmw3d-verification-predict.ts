/** Independent inference: no reference labels or fit functions are loaded. */
import {readFileSync,writeFileSync} from 'node:fs';
import {evaluateExperimentalCorrection,correctionFeatures,type ExperimentalBundle,type Candidates,type Mode} from '../client/src/lib/pose/learned-correction';
const frozen=JSON.parse(readFileSync('frozen-evidence/frozen.json','utf8')) as {status:string;developmentSubjects:string[];choices:Record<string,string>;bundle:ExperimentalBundle};
const d=JSON.parse(readFileSync('benchmark-work/holdout-results.json','utf8'));
if(frozen.status!=='frozen-for-independent-research-verification'||d.split!=='verification'||d.subjects.length!==4||new Set(d.subjects).size!==4||d.subjects.some((s:string)=>frozen.developmentSubjects.includes(s)))throw Error('Invalid independent cohort or freeze');
const predict=(c:Candidates,k:string,name:string):number|undefined=>{
 if(name==='affine'||name==='multimodel')return evaluateExperimentalCorrection(frozen.bundle,c,k,name as Mode);
 if(name==='anchor')return correctionFeatures(c,k,'affine')?.anchor;
 const a=c[name]?.[k];return Number.isFinite(a)?a:undefined;
};
const rows=d.rows.map((r:{id:string;subject:string;candidates:Candidates})=>{
 if('expected' in r)throw Error('Reference angles leaked into inference');
 const candidates:Candidates={selected:{},anchor:{},full_base:{},heavy_base:{},rtmw3d_posecrop_pinhole:{}};
 for(const [key,choice] of Object.entries(frozen.choices)){
  for(const name of Object.keys(candidates)){
   const a=predict(r.candidates,key,name==='selected'?choice:name);
   if(a!==undefined)candidates[name][key]=a;
  }
 }
 return {id:r.id,subject:r.subject,candidates};
});
if(rows.length!==288)throw Error('Unexpected number of verification frames');
writeFileSync('benchmark-work/verification-predictions.json',JSON.stringify({split:d.split,subjects:d.subjects,rows},null,2));
console.log('VERIFICATION PREDICTIONS FROZEN',rows.length);

import {readFileSync} from 'node:fs';
import {evaluateExperimentalCorrection,type ExperimentalBundle,type Candidates,type Mode} from '../client/src/lib/pose/learned-correction';
const bundle=JSON.parse(readFileSync('benchmark-work/learned-models.json','utf8')) as ExperimentalBundle;
const cases=JSON.parse(readFileSync('benchmark-work/learned-parity.json','utf8')) as {mode:Mode;key:string;candidates:Candidates;expected:number}[];
if(!cases.length)throw Error('No parity cases');
for(const c of cases){
 const got=evaluateExperimentalCorrection(bundle,c.candidates,c.key,c.mode);
 if(got===undefined||Math.abs(got-c.expected)>1e-8)throw Error('Prediction parity failed '+c.mode+' '+c.key+' '+got+' vs '+c.expected);
}
console.log('Python / browser TypeScript prediction parity:',cases.length,'passed');

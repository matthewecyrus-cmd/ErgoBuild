/** Source-time exposure summaries. These are sampled posture indicators,
 * not cumulative injury probabilities or full-shift extrapolations. */
import type {ErgoSnapshot} from './ergo-engine';
export type ExposureSummary={rateHz:number;durationSec:number;observedSec:number;unobservedSec:number;highCandidateSec:number;rulaBands:number[];rebaBands:number[];longestHighSec:number;reviewSec:number};
export function summarizeExposure(samples:ErgoSnapshot[],durationSec:number,rateHz:number):ExposureSummary{
 if(!Number.isFinite(durationSec)||durationSec<0||!Number.isFinite(rateHz)||rateHz<=0)throw new RangeError('Invalid exposure timeline');
 const result:ExposureSummary={rateHz,durationSec,observedSec:0,unobservedSec:durationSec,highCandidateSec:0,rulaBands:[0,0,0,0],rebaBands:[0,0,0,0,0],longestHighSec:0,reviewSec:0};
 const unique=new Map<number,ErgoSnapshot>();
 for(const s of samples){const i=s.sampleIndex;if(i===undefined||!Number.isInteger(i)||i<0||i/rateHz>=durationSec||unique.has(i))continue;unique.set(i,s);}
 let last=-2,run=0;
 for(const [i,s] of Array.from(unique.entries()).sort((a,b)=>a[0]-b[0])){
  const dt=Math.min(1/rateHz,durationSec-i/rateHz);
  const r=s.rula.score,b=s.reba.score;
  if(!Number.isInteger(r)||r<1||r>7||!Number.isInteger(b)||b<1||b>15){run=0;last=-2;continue;}
  result.observedSec+=dt;
  result.rulaBands[r<=2?0:r<=4?1:r<=6?2:3]+=dt;
  result.rebaBands[b===1?0:b<=3?1:b<=7?2:b<=10?3:4]+=dt;
  const high=r>=5||b>=8;
  if(high){result.highCandidateSec+=dt;run=(i===last+1?run:0)+dt;result.longestHighSec=Math.max(run,result.longestHighSec);}else run=0;
  if(Object.values(s.jointEvidence??{}).some(q=>q.review))result.reviewSec+=dt;
  last=i;
 }
 result.unobservedSec=Math.max(0,durationSec-result.observedSec);
 return result;
}

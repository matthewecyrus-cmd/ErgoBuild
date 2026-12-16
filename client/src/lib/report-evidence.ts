import type {SessionRecord} from './ergo-engine';
export function reviewSummary(s:SessionRecord):string{
 const q=s.scoreReview;if(!q)return '';
 const version=s.analysisVersion==='release-rc1'?'RC1 source-time exposure and body-local estimates; camera pitch assumed level. ':s.analysisVersion==='field-qa-v8'?'v8 body-local segment estimates and length consistency QA; camera assumed level. ':s.analysisVersion==='field-qa-v7'?'v7 body-local segment estimates; camera assumed level. ':'';
 return version+'Provisional candidate scores; selected-input sensitivity (not a confidence interval): RULA '+q.rula.join('-')+', REBA '+q.reba.join('-')+'. Dedicated hand matches: L '+q.handMatches.left+'/'+q.sampleCount+', R '+q.handMatches.right+'/'+q.sampleCount+'. Verify worksheet adjustments, actual support, force and exposure. Unverified joint bars are omitted, not scored as zero risk.';
}
export function skeletalSummaryText(s:SessionRecord):string{
 const q=s.skeletalSummary;if(!q)return '';
 return 'Model-derived length consistency: '+q.ready+'/'+q.samples+' accepted samples fully calibrated; '+q.flagged+' reviewable, '+q.severe+' with severe length deviation. '+Object.keys(q.references).length+'/10 segment references available. Consistency is not measurement accuracy; raw candidate peaks are retained. Bounded two-link fits, when feasible, are stored as diagnostic alternatives in peak QA data.';
}
export function peakEvidence(s:SessionRecord){
 return (['rula','reba'] as const).flatMap(method=>{
   const index=method==='rula'?s.peakRulaFrame:s.peakRebaFrame;
   const frame=s.snapshots[index];
   if(!frame)return [];
   const score=frame[method];
   return [{method:method.toUpperCase(),index,score:score.score,side:score.selectedSide??'not specified',range:score.reviewRange,components:score.components,evidence:frame.jointEvidence??{},timestamp:frame.timestamp,angles:frame.angles,segments:frame.segmentAngles??{}}];
 });
}

/** Historical RSI was a different, normalized index; do not present it as 2017 RSI. */
export function hasRevisedRsi(s:SessionRecord):boolean{return (s.analysisVersion==='field-qa-v5'||s.analysisVersion==='field-qa-v6'||s.analysisVersion==='field-qa-v7'||s.analysisVersion==='field-qa-v8'||s.analysisVersion==='release-rc1')&&Number.isFinite(s.avgRsi)&&s.snapshots.some(x=>!x.rsi.notApplicable&&typeof x.rsi.components.IM==='number');}

/** Only v6 sessions contain independent RNLE measurements and eligibility. */
export function hasMeasuredRnle(s:SessionRecord):boolean{return (s.analysisVersion==='field-qa-v6'||s.analysisVersion==='field-qa-v7'||s.analysisVersion==='field-qa-v8'||s.analysisVersion==='release-rc1')&&Number.isFinite(s.avgNiosh)&&s.snapshots.some(x=>!x.niosh.notApplicable&&typeof x.niosh.components.originRWL==='number');}

/** Export capture data without video, names, task name, department or session identifier.
 * Empty expected fields are intentionally NOT reference measurements. */
export function geometryCapture(s:SessionRecord){
 const indices=Array.from(new Set([s.peakRulaFrame,s.peakRebaFrame]));
 const frames=indices.flatMap(i=>{
  const f=s.snapshots[i];
  if(!f?.geometryLandmarks||f.geometryLandmarks.length!==33)return [];
  return [{id:'sample-'+(f.sampleIndex??i),group:'field',landmarks:f.geometryLandmarks.map(p=>({x:p.x,y:p.y,z:p.z,visibility:p.visibility??0})),expected:{},estimated:f.segmentAngles??{},sampleTimeMs:s.source==='camera'?f.timestamp-s.snapshots[0].timestamp:f.timestamp,skeletalQuality:f.skeletalQuality}];
 });
 return {schema:'ergokit-segment-reference-v1',provenance:'cv-vs-independent-reference',frames,
 instruction:'Draft capture only. Add independently measured expected angles before running the benchmark. Never copy the estimated values into expected.'};
}

export function exposureText(s:SessionRecord){const e=s.exposure;if(!e)return '';return `Sampled exposure (${e.rateHz} Hz): ${e.observedSec.toFixed(1)} s observed / ${e.durationSec.toFixed(1)} s analyzed; ${e.unobservedSec.toFixed(1)} s unobserved. RULA ≥5 or REBA ≥8 candidate posture: ${e.highCandidateSec.toFixed(1)} s; longest consecutive high band ${e.longestHighSec.toFixed(1)} s. These are clip estimates, not full-shift exposure.`;}

import type {SessionRecord} from './ergo-engine';
export function reviewSummary(s:SessionRecord):string{
 const q=s.scoreReview;if(!q)return '';
 const version=s.analysisVersion==='field-qa-v7'?'v7 body-local segment estimates; camera assumed level. ':'';
 return version+'Provisional candidate scores; selected-input sensitivity (not a confidence interval): RULA '+q.rula.join('-')+', REBA '+q.reba.join('-')+'. Dedicated hand matches: L '+q.handMatches.left+'/'+q.sampleCount+', R '+q.handMatches.right+'/'+q.sampleCount+'. Verify worksheet adjustments, actual support, force and exposure. Unverified joint bars are omitted, not scored as zero risk.';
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
export function hasRevisedRsi(s:SessionRecord):boolean{return (s.analysisVersion==='field-qa-v5'||s.analysisVersion==='field-qa-v6'||s.analysisVersion==='field-qa-v7')&&Number.isFinite(s.avgRsi)&&s.snapshots.some(x=>!x.rsi.notApplicable&&typeof x.rsi.components.IM==='number');}

/** Only v6 sessions contain independent RNLE measurements and eligibility. */
export function hasMeasuredRnle(s:SessionRecord):boolean{return (s.analysisVersion==='field-qa-v6'||s.analysisVersion==='field-qa-v7')&&Number.isFinite(s.avgNiosh)&&s.snapshots.some(x=>!x.niosh.notApplicable&&typeof x.niosh.components.originRWL==='number');}

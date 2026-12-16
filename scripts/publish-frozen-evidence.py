"""Publish evaluation evidence from fixed models, never select or refit.
The four unseen participants are the sampling units; frames/views are correlated.
"""
from pathlib import Path
import importlib.util,json,statistics
p=Path(__file__).with_name('frozen-sequence-validation.py')
spec=importlib.util.spec_from_file_location('frozen',p)
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
P='frozen_sequence';B='full_base';M=f.s.PRIMARY;E='expanded_eight_train'
def read(p):return json.loads(Path(p).read_text())
def pct(x):return 'n/a' if x is None else f'{100*x:.1f}%'
def deg(x):return 'n/a' if x is None else f'{x:.2f}°'
def macro(report,require_complete=True):
 v=list(report['overall'].values())
 assert len(v)==len(f.m.KEYS)
 complete=all(q['mae'] is not None and q['coverage'] is not None for q in v)
 if require_complete:assert complete
 return {'macroMAE':statistics.mean(q['mae'] for q in v) if complete else None,
         'macroCoverage':statistics.mean(q['coverage'] for q in v) if all(q['coverage'] is not None for q in v) else None,
         'gateCount':sum(q['finalPass'] for q in v)}
def main():
 primary=read('fresh-validation-report.json');secondary=read('expanded-sequence-validation.json')
 prior=read('frozen-sequence/freeze.json');expanded=read('expanded-sequence/freeze.json')
 cohort=primary['cohort'];assert cohort==secondary['cohort'] and len(cohort)==len(set(cohort))==4
 assert set(cohort).isdisjoint(f.SEEN) and primary['scoredSubjects']==sorted(cohort)
 assert primary['frames']==secondary['frames']
 assert primary['modelSHA256']==secondary['primarySHA256']==prior['modelSHA256']=='003968b5aa1d189875acdff274a7de1ff76ec9b8687e41aec2c1d8a509e67a76'
 assert secondary['secondarySHA256']==expanded['modelSHA256']=='25061788a7264386f7c20344d6e2fd0dc2e7229fd6d699e5d96f54e2a2319549'
 assert set(primary['methods'])=={B,M,P}
 assert set(secondary['methods'])=={B,M,P,E}
 for n in (B,M,P):assert primary['methods'][n]==secondary['methods'][n],n
 rows=[];pred={};seen=set();groups=set()
 for d in sorted(Path('fresh-artifacts').glob('fresh-temporal-*')):
  raw,sub=f.read_rows(d/'temporal-predictions.json')
  sel=read(d/'fresh-selection.json');fp=read(d/'fresh-predictions.json')
  assert sub in cohort and sub not in seen and sub==cohort[sel['rank']]
  assert fp['modelSHA256']==prior['modelSHA256'] and fp['sourceSHA256']==f.sha(d/'temporal-predictions.json')
  seen.add(sub);groups.update(f.s.group(r) for r in raw)
  for n in (B,M,P):f.merge(pred.setdefault(n,{}),fp['predictions'][n])
  rows.extend(f.attach(raw,d/'temporal-reference.json'))
 assert seen==set(cohort) and len(rows)==primary['frames']==len({r['id'] for r in rows})
 assert len(groups)==24 and all(sum(g[0]==s for g in groups)==6 for s in cohort)
 assert len({(g[1],g[2]) for g in groups})==6
 methods=secondary['methods'];summ={n:macro(a) for n,a in methods.items()}
 matched={k:f.s.paired(rows,pred[P],pred[B],k) for k in f.m.KEYS}
 subjects={sub:{n:macro({'overall':a['bySubject'][sub]},require_complete=False) for n,a in methods.items()} for sub in sorted(cohort)}
 report={'scope':'Untouched participant evaluation of two prespecified offline models; same dataset and camera/task protocols, not a field-site or live-mode validation. No model selection or release approval. Repeated frames and camera views are not independent people.',
         'cohort':cohort,'frames':len(rows),'singleCameraTrials':len(groups),'primarySHA256':prior['modelSHA256'],'secondarySHA256':expanded['modelSHA256'],'summary':summ,'primaryMatchedVsRaw':matched,'bySubject':subjects,'methods':methods,'secondaryPairedVsPrimary':secondary['pairedExpandedVsPrimary']}
 f.dump('verified-accuracy-evidence.json',report)
 lines=['# ErgoKit continuous-video accuracy evidence','',report['scope'],'',f"Four unseen participants: {', '.join(cohort)}. {len(rows):,} synchronized 10 Hz samples, {len(groups)} single-camera trials. No cross-camera inputs.",'',
 '| Method | Equal-angle mean MAE | Equal-angle mean coverage | Gates passed |','|---|---:|---:|---:|']
 labels={B:'Raw Full IMAGE',M:'Prior motion + correction',P:'Primary (locked four-train)',E:'Secondary (locked eight-train)'}
 for n in (B,M,P,E):
  a=summ[n];lines.append(f"| {labels[n]} | {deg(a['macroMAE'])} | {pct(a['macroCoverage'])} | {a['gateCount']}/10 |")
 lines+=['','## Per-angle results','', 'Each gate requires MAE ≤5°, P90 ≤10°, coverage ≥95%, and posture-band agreement ≥85% where defined. MAEs are pooled per angle over available estimates; the macro average weights the ten angles equally. Coverage uses all reference opportunities. The paired table below holds opportunities fixed.','',
 '| Angle | Raw MAE / cover | Primary MAE / P90 / cover / band / gate | Secondary MAE / P90 / cover / band / gate |','|---|---|---|---|']
 def cell(a):return ' / '.join((deg(a['mae']),deg(a['p90']),pct(a['coverage']),pct(a['bandAgreement']),'PASS' if a['finalPass'] else 'FAIL'))
 for k in f.m.KEYS:
  raw=methods[B]['overall'][k]
  lines.append(f"| {k} | {deg(raw['mae'])} / {pct(raw['coverage'])} | {cell(methods[P]['overall'][k])} | {cell(methods[E]['overall'][k])} |")
 lines+=['','## Matched comparison: primary vs raw baseline','','| Angle | Matched samples | Raw MAE | Primary MAE |','|---|---:|---:|---:|']
 for k,q in matched.items():lines.append(f"| {k} | {q['n']:,} | {deg(q['baselineMAE'])} | {deg(q['candidateMAE'])} |")
 lines+=['','## Motion fidelity: primary vs raw baseline','','| Angle | Raw / primary velocity MAE (°/s) | Raw / primary matched peak MAE |','|---|---|---|']
 for k in f.m.KEYS:
  a=methods[B]['trajectory'][k];b=methods[P]['trajectory'][k]
  def rate(v):return 'n/a' if v is None else f'{v:.2f}'
  lines.append(f"| {k} | {rate(a['velocityMAE'])} / {rate(b['velocityMAE'])} | {deg(a['matchedPeakMAE'])} / {deg(b['matchedPeakMAE'])} |")
 lines+=['','## Subject-level variation','','Not an independence assumption over video frames. With four participants the observed subject spread is descriptive, not a population guarantee.','',
 '| Participant | Raw macro MAE | Primary macro MAE | Secondary macro MAE | Primary gates | Secondary gates |','|---|---:|---:|---:|---:|---:|']
 for sub,a in subjects.items():
  lines.append(f"| {sub} | {deg(a[B]['macroMAE'])} | {deg(a[P]['macroMAE'])} | {deg(a[E]['macroMAE'])} | {a[P]['gateCount']}/10 | {a[E]['gateCount']}/10 |")
 lines+=['','The primary and secondary model checksums, full stratified metrics, trajectory counts and matched comparison are in verified-accuracy-evidence.json. No candidate is automatically promoted.']
 Path('verified-accuracy-evidence.md').write_text('\n'.join(lines)+'\n')
 print('VERIFIED_ACCURACY',json.dumps(summ),flush=True)
 print('\n'.join(lines),flush=True)
if __name__=='__main__':main()

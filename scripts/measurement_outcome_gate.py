"""Locked outcome evaluation, deliberately not a deployment authorization.

Reference/policy hashes are supplied in the predeclared manifest. Predicted
scores are joined by subject, recording, camera, native frame and assessment
type. Every eligible reference stays in the denominator.
"""
import csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path

KEYS=('subject_id','recording_id','camera_id','frame_id','score_type')
SCHEMES={'RULA':(7,(2,4,6,7)), 'REBA':(15,(1,3,7,10,15))}
COMPONENTS={'leftElbow_base_component':2,'rightElbow_base_component':2,'leftKnee_base_component':3,'rightKnee_base_component':3}
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(row):
    k=tuple(row.get(s,'').strip() for s in KEYS)
    if not all(k) or not k[3].isdigit() or str(int(k[3]))!=k[3]:raise ValueError('incomplete or noncanonical native ID')
    return k
def load(path,cols):
    d={}
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames) or not set((*KEYS,*cols))<=set(reader.fieldnames):raise ValueError('incorrect schema')
        for row in reader:
            if None in row or any(v is None for v in row.values()):raise ValueError('malformed CSV row')
            k=key(row)
            if k in d:raise ValueError('duplicate frame/assessment ID')
            d[k]={c:row[c] for c in cols}
    if not d:raise ValueError('empty dataset')
    return d
def score(value,maxscore,reference=False):
    if value is None or not str(value).strip():
        if reference:raise ValueError('missing reference score')
        return None
    try:x=float(value)
    except (TypeError,ValueError):raise ValueError('invalid score')
    if not math.isfinite(x) or x!=int(x) or not 1<=x<=maxscore:raise ValueError('score outside integer assessment domain')
    return int(x)
def band(s,ends):
    return next(i for i,e in enumerate(ends) if s<=e)
def rate(n,d):return 100*n/d if d else None
def metrics(rows,threshold,ends):
    n=len(rows);valid=[(r,p) for r,p in rows if p is not None]
    hi=sum(r>=threshold for r,p in rows);lo=n-hi
    tp=sum(r>=threshold and p>=threshold for r,p in valid);fp=sum(r<threshold and p>=threshold for r,p in valid)
    fn_scored=sum(r>=threshold and p<threshold for r,p in valid);tn=sum(r<threshold and p<threshold for r,p in valid)
    missing_hi=sum(r>=threshold and p is None for r,p in rows);missing_lo=sum(r<threshold and p is None for r,p in rows)
    return {'n_reference':n,'n_scored':len(valid),'coverage_pct':rate(len(valid),n),
      'exact_pct':rate(sum(r==p for r,p in valid),n),
      'within_1_pct':rate(sum(abs(r-p)<=1 for r,p in valid),n) if ends is not None else None,
      'action_agreement_pct':rate(sum(band(r,ends)==band(p,ends) for r,p in valid),n) if ends is not None else None,
      'elevated_recall_pct':rate(tp,hi),'elevated_precision_pct':rate(tp,tp+fp),'false_elevated_pct':rate(fp,lo),
      'under_or_missing':sum(p is None or p<r for r,p in rows),
      'high_reference':hi,'low_reference':lo,'tp':tp,'fp':fp,'fn_scored':fn_scored,'tn':tn,'missing_high':missing_hi,'missing_low':missing_lo}
def compare(rows,threshold,ends):
    return {m:metrics([(r,p) for r,b,c in rows for p in [b if m=='baseline' else c]],threshold,ends) for m in ('baseline','candidate')}
def partition(joined,scheme,threshold,ends):
    rows=[(k,v) for k,v in joined.items() if k[-1]==scheme]
    if not rows:raise ValueError('no rows for specified assessment')
    out={'all':compare([v for k,v in rows],threshold,ends)}
    for label,i in [('by_subject',0),('by_camera',2),('by_recording',1)]:
        groups=defaultdict(list)
        # recording name can be reused across subjects
        for k,v in rows:groups[k[i] if i!=1 else '/'.join(k[:2])].append(v)
        out[label]={g:compare(v,threshold,ends) for g,v in sorted(groups.items())}
    return out
def joined_csv(path,expected_sha):
    if digest(path)!=expected_sha:raise ValueError('historical CSV checksum mismatch')
    d=load(path,('ref_score','baseline_score','hybrid_score','cohort_status'))
    joined={}
    for k,r in d.items():
        if r['cohort_status']!='retrospective_exposed_not_independent' or k[-1] not in COMPONENTS:raise ValueError('not locked retrospective component data')
        n=COMPONENTS[k[-1]]
        joined[k]=(score(r['ref_score'],n,True),score(r['baseline_score'],n),score(r['hybrid_score'],n))
    frame_ids={k[:-1] for k in joined}
    if any({k[:-1] for k in joined if k[-1]==s}!=frame_ids for s in COMPONENTS):raise ValueError('incomplete component frame roster')
    out={s:partition(joined,s,2,None) for s in COMPONENTS}
    return {'scope':'retrospective base component observations; not grand scores, not independent, no release decision','csv_sha256':expected_sha,
     'row_count':len(joined),'frame_view_count':len({k[:-1] for k in joined}),'subjects':sorted({k[0] for k in joined}),'schemes':out,'promotion_approved':False}
LIMIT_KEYS=('min_subjects','min_frames','min_subject_high','min_subject_low','min_coverage_pct','min_exact_pct','min_within_1_pct','min_action_agreement_pct','min_elevated_recall_pct','max_false_elevated_pct','max_recall_regression_pp','max_exact_regression_pp','max_false_elevation_regression_pp')
def full_evaluation(refs,preds,manifest):
    """No default clinical thresholds: lock policy before prediction evaluation.
    The manifest is external evidence, not proof that provenance claims are true.
    """
    if manifest.get('reference_sha256')!=digest(refs):raise ValueError('reference lock mismatch')
    hd=manifest.get('holdout_subjects');dev=manifest.get('development_subjects')
    if not isinstance(hd,list) or not hd or not isinstance(dev,list) or not dev or any(not isinstance(x,str) or not x.strip() for x in hd+dev) or len(hd)!=len(set(hd)) or len(dev)!=len(set(dev)):raise ValueError('explicit unique development and holdout subject lists required')
    if set(hd)&set(dev):raise ValueError('development/holdout overlap')
    if manifest.get('reference_kind')!='independent_full_assessment':raise ValueError('reference is not declared independent complete assessment')
    if not manifest.get('reference_provenance') or not manifest.get('frozen_candidate_id') or not manifest.get('frozen_baseline_id'):raise ValueError('reference and estimator provenance required')
    rules=manifest.get('schemes')
    if not isinstance(rules,dict) or not rules or not set(rules)<=set(SCHEMES):raise ValueError('explicit RULA/REBA policy required')
    for s,p in rules.items():
        if not isinstance(p,dict) or set(p)!=set(LIMIT_KEYS)|{'elevated_score'}:raise ValueError('incomplete or unknown threshold policy')
        if type(p['elevated_score']) is not int or not 2<=p['elevated_score']<=SCHEMES[s][0]:raise ValueError('invalid elevated decision cutoff')
        for k in LIMIT_KEYS:
            x=p[k]
            if k in ('min_subjects','min_frames','min_subject_high','min_subject_low'):
                if type(x) is not int or x<1:raise ValueError('invalid minimum support')
            elif isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=100:raise ValueError('invalid percentage limit')
    rd=load(refs,('ref_score',));pd=load(preds,('baseline_score','candidate_score'))
    if set(pd)-set(rd):raise ValueError('prediction has unknown reference ID')
    if {k[0] for k in rd}!=set(hd) or {k[-1] for k in rd}!=set(rules):raise ValueError('reference roster or assessment mismatch')
    join={}
    for k,r in rd.items():
        p=pd.get(k,{});n=SCHEMES[k[-1]][0]
        join[k]=(score(r['ref_score'],n,True),score(p.get('baseline_score'),n),score(p.get('candidate_score'),n))
    output={};failures=[]
    for s,policy in rules.items():
        result=partition(join,s,policy['elevated_score'],SCHEMES[s][1]);output[s]=result
        if len(result['by_subject'])<policy['min_subjects'] or set(result['by_subject'])!=set(hd):failures.append(s+':subject_support')
        if result['all']['candidate']['n_reference']<policy['min_frames']:failures.append(s+':frame_support')
        for name,m in [('all',result['all']),*result['by_subject'].items()]:
            b,c=m['baseline'],m['candidate'];prefix=f'{s}/{name}:'
            if c['high_reference']<policy['min_subject_high'] or c['low_reference']<policy['min_subject_low']:failures.append(prefix+'class_support')
            for mt,gate in [('coverage_pct','min_coverage_pct'),('exact_pct','min_exact_pct'),('within_1_pct','min_within_1_pct'),('action_agreement_pct','min_action_agreement_pct'),('elevated_recall_pct','min_elevated_recall_pct')]:
                if c[mt] is None or c[mt]<policy[gate]:failures.append(prefix+mt)
            if c['false_elevated_pct'] is None or c['false_elevated_pct']>policy['max_false_elevated_pct']:failures.append(prefix+'false_elevation')
            if b['n_scored']!=b['n_reference']:failures.append(prefix+'incomplete_baseline')
            for mt,gate in [('exact_pct','max_exact_regression_pp'),('elevated_recall_pct','max_recall_regression_pp')]:
                if b[mt] is None or c[mt] is None or b[mt]-c[mt]>policy[gate]:failures.append(prefix+mt+'_regression')
            if b['false_elevated_pct'] is None or c['false_elevated_pct'] is None or c['false_elevated_pct']-b['false_elevated_pct']>policy['max_false_elevation_regression_pp']:failures.append(prefix+'false_elevation_regression')
    return {'scope':'declared locked independent grand-score evaluation; verify provenance and scoring protocol separately','reference_sha256':digest(refs),'predictions_sha256':digest(preds),'manifest':manifest,'schemes':output,'failures':failures,'statistical_gate_passed':not failures,'promotion_approved':False,'deployment_requires_separate_provenance_legal_cpu_and_intended_use_validation':True}
